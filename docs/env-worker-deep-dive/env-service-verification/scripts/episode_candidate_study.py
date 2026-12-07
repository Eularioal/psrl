"""Compare reservation modes on natural short gaps and a whole service lifecycle."""

import argparse
import asyncio
import json
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

from auto_reservation_study import Study
from roofline_sweep import gpu_snapshot


class CandidateStudy(Study):
    async def prepare(self):
        await super().prepare()
        self.data["boundary"] = (
            "Current EnvRouter and managed Docker on one dedicated GPU. "
            "No PSRL policy training, model gateway, sharing or whole GPU borrowing. "
            "PostTrain uses no inserted gap. Resident inference preserves one server per session "
            "in all modes and wraps its complete lifespan in one GPU command."
        )
        if self.args.workload == "resident":
            source = self.out / "source"
            for name in ("server.py", "samples.jsonl"):
                shutil.copy2(self.args.resident_assets / name, source / name)
            shutil.copy2(Path(__file__).with_name("resident_lifecycle_probe.py"), source / "resident_probe.py")
            (source / "entry.py").write_text(
                "import importlib.metadata,runpy\n"
                "from fast_package_metadata import packages_distributions\n"
                "original=importlib.metadata.packages_distributions\n"
                "importlib.metadata.packages_distributions=packages_distributions\n"
                "try:\n import transformers\n"
                "finally:\n importlib.metadata.packages_distributions=original\n"
                "import torch\n"
                "assert torch.cuda.is_available(), 'CUDA is unavailable.'\n"
                "assert (torch.arange(32,device='cuda')+1).sum().item()==528, 'CUDA readback failed.'\n"
                "runpy.run_path('/study/server.py',run_name='__main__')\n"
            )
        self.save()

    async def resident_trial(self, mode, repetition):
        name = f"{repetition}-{mode}-resident"
        row = {"id": name, "mode": mode, "sessions": {}}
        self.data["trials"].append(row)
        started = time.monotonic()
        env, handle, record = await self.create(mode, name, "a", contract="resident_state")
        row["sessions"]["a"] = record
        try:
            expected = "episode" if mode == "auto" else mode
            assert handle.lease.gpu_reservation == expected, "Unexpected resolved reservation."
            submitted = time.monotonic()
            result = await env.exec_gpu(
                shlex.join([sys.executable, "/study/resident_probe.py"]),
                timeout_sec=360,
                wait_timeout_sec=240,
            )
            folder = self.out / name / "a"
            (folder / "stdout.txt").write_text(result.stdout or "")
            (folder / "stderr.txt").write_text(result.stderr or "")
            if result.return_code:
                raise RuntimeError(f"Resident lifecycle failed in {folder!r}.")
            outcome = json.loads((folder / "artifact/resident-result.json").read_text())
            assert outcome["same_server"] and outcome["server_reaped"], "Resident state check failed."
            row.update(command_wall_s=time.monotonic() - submitted, result=outcome,
                       reservation=dict(env.last_gpu_command))
        finally:
            await self.close(env, handle)
        row.update(total_s=time.monotonic() - started, after=gpu_snapshot(self.args.gpu))
        assert not row["after"]["pids"] and row["after"]["used_mib"] < 64, "GPU was not released."
        self.save()


async def main(args):
    study = CandidateStudy(args)
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    try:
        async with asyncio.timeout(args.timeout):
            await study.prepare()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, task.cancel)
            study.data["status"] = "running"
            for repetition in range(2):
                modes = ("episode", "auto", "command") if repetition == 0 else ("command", "auto", "episode")
                for mode in modes:
                    if args.before_trial:
                        await asyncio.to_thread(
                            subprocess.run, [sys.executable, str(args.before_trial)], check=True, timeout=60
                        )
                    if args.workload == "resident":
                        await study.resident_trial(mode, repetition)
                    else:
                        await study.trial(mode, 0, repetition)
            if args.workload == "posttrain":
                commands = [c for t in study.data["trials"] for s in t["sessions"].values() for c in s["commands"]]
                hashes = {c["result"]["tensor_sha256"] for c in commands if c["phase"] == "train"}
                scores = {c["result"]["reward"] for c in commands if c["phase"] == "verify"}
                assert len(hashes) == len(scores) == 1, "PostTrain work or scores differ."
                study.data.update(hashes=sorted(hashes), scores=sorted(scores), gpu_commands=len(commands))
            else:
                outputs = {tuple(t["result"]["texts"]) for t in study.data["trials"]}
                assert len(outputs) == 1, "Deterministic inference responses differ between arms."
                study.data.update(responses=[list(x) for x in outputs], requests=12, gpu_commands=6)
            study.data["status"] = "passed"
    except BaseException:
        study.data.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        await study.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "output", "model", "data", "resident-assets"):
        parser.add_argument("--" + name, type=Path, required=name != "resident-assets")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--node-ip", required=True)
    parser.add_argument("--workload", choices=("posttrain", "resident"), required=True)
    parser.add_argument("--image", default="psrl-vision-runtime:20261129")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--gpu-pool-mb", type=int, default=24576)
    parser.add_argument("--gpu-demand-mb", type=int, default=20000)
    parser.add_argument("--host-memory-mb", type=int, default=32768)
    parser.add_argument("--container-python-site", type=Path)
    parser.add_argument("--before-trial", type=Path)
    parser.add_argument("--timeout", type=float, default=1800)
    asyncio.run(main(parser.parse_args()))
