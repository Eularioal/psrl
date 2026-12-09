"""Check real episode and command tool contracts before loading any language model."""

import argparse
import asyncio
import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from native_owned_cleanup import cleanup_owned
from rollout_resource_service import ResourceEnvService, router_config
from run_rlinf_science_dynamic import sample, write


async def probe(template, output):
    import ray
    from psrl.workers.env_service.router import create_env_router

    rows = []
    for name in ("episode_static", "command_static", "env_full"):
        settings = dict(template)
        folder = output / name
        folder.mkdir()
        tag = "contract-" + uuid.uuid4().hex[:12]
        settings.update(output=str(folder), tag=tag, router_name=tag, elastic=False,
                        resource_policy=name, reservation="episode" if name == "episode_static" else "command",
                        warm_size=0, cpu_prepare=False, migration={"enabled": False})
        temporary = "/tmp/rc-" + uuid.uuid4().hex[:8]
        os.environ["RAY_TMPDIR"] = temporary
        os.environ.pop("RAY_ADDRESS", None)
        ray.init(address="local", _node_ip_address=settings["node_ip"], _temp_dir=temporary,
                 num_gpus=0, num_cpus=24, namespace=tag, include_dashboard=False)
        service = None
        try:
            router = create_env_router(router_config(settings))
            service = ResourceEnvService(settings, router)
            service.states = {rank: "resident" if rank < 2 else "borrowed" for rank in range(6)}
            for benchmark in settings["benchmarks"]:
                task = dict(task_id=uuid.uuid4().hex, benchmark=benchmark, epochs=1, learning_rate=0.001)
                commands = []
                for mode in ("train", "verify"):
                    result = await service.dispatch(dict(task, mode=mode))
                    admission = result["admission"]
                    assert admission["gpu_indices"] and set(admission["gpu_indices"]) <= {4, 5, 6, 7}
                    assert admission["capacity_released"] == (name != "episode_static")
                    assert result["result"]["cuda_readback"] == 528
                    commands.append(result)
                if name == "episode_static":
                    assert commands[0]["container"] == commands[1]["container"]
                    assert commands[0]["admission"]["gpu_indices"] == commands[1]["admission"]["gpu_indices"]
                    assert task["task_id"] in service.tools.executor.owners
                await service.dispatch(dict(method="finish", task_id=task["task_id"]))
                if name == "episode_static":
                    assert not service.tools.executor.owners
                rows.append(dict(arm=name, benchmark=benchmark, commands=commands))
                write(output / "progress.json", rows)
        finally:
            try:
                if service is not None:
                    await service.tools.close()
                    await service.router.close_gpu_control_clients.remote()
                    service.save()
            finally:
                cleanup = cleanup_owned(tag)
                ray.shutdown()
                write(folder / "cleanup.json", cleanup)
        assert cleanup["complete"]
    return rows


def main(args):
    args.output.mkdir(exist_ok=False)
    settings = json.loads(args.settings.read_text())
    state = dict(status="running", started_at=time.time(), scope="Tool admission and lifecycle only. Zero LLM steps.")
    write(args.output / "status.json", state)
    with Path("/tmp/psrl-vision-startup-optimized-20261130.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            before = sample()
            write(args.output / "preflight.json", before)
            if not before["idle"]:
                raise RuntimeError("The node has external GPU work.")
            subprocess.run([sys.executable, str(args.settings.parent.parent / "poll-runtime.py"), "prepare"],
                           timeout=150, check=True)
            subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=True)
            subprocess.run(["docker", "image", "inspect", settings["image"]],
                           capture_output=True, timeout=10, check=True)
            async def bounded():
                async with asyncio.timeout(600):
                    return await probe(settings, args.output)
            rows = asyncio.run(bounded())
            state.update(status="complete", cases=len(rows), gpu_commands=2 * len(rows))
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            raise
        finally:
            for _ in range(20):
                after = sample()
                if after["idle"]:
                    break
                time.sleep(1)
            state.update(physical_release=after["idle"], finished_at=time.time())
            write(args.output / "status.json", state)
        if not state["physical_release"]:
            raise RuntimeError("The probe did not physically release all GPU resources.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
