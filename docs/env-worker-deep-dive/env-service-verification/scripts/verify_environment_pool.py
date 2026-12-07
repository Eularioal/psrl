"""Compare fresh and reused EnvWorker containers with the real CPU admission ledger."""

import argparse
import asyncio
import hashlib
import json
import shlex
import subprocess
import sys
import time
import uuid
from builtins import ExceptionGroup
from pathlib import Path
from types import SimpleNamespace

from harbor.models.task.config import EnvironmentConfig, NetworkPolicy
from harbor.models.trial.paths import TrialPaths
from psrl.workers.env_service.client import EnvServiceClient
from psrl.workers.env_service.environment_pool import EnvironmentPool, ManagedEnvironmentSlot
from psrl.workers.env_service.router import EnvRouterCore
from psrl.workers.env_service.types import EnvDemand
from psrl.workers.env_worker.harbor import EnvWorkerEnvironment

RESET = """
import os, pathlib, shutil
parent = os.getpid()
allowed = {1}
while parent > 1:
    allowed.add(parent)
    fields = pathlib.Path(f'/proc/{parent}/stat').read_text().rsplit(')', 1)[1].split()
    parent = int(fields[1])
unexpected = [int(p.name) for p in pathlib.Path('/proc').iterdir() if p.name.isdigit() and int(p.name) not in allowed]
assert not unexpected, f'Unfinished task processes: {unexpected}'
shutil.rmtree('/tmp/pool-task', ignore_errors=False) if pathlib.Path('/tmp/pool-task').exists() else None
assert not pathlib.Path('/tmp/pool-task').exists()
"""


async def execute(environment, source):
    result = await environment.exec(shlex.join(["python3", "-c", source]), timeout_sec=10)
    if result.return_code:
        raise RuntimeError(f"Controlled tool failed: {result.stderr!r} {result.stdout!r}.")
    return result.stdout.strip()


async def run_arm(args, name):
    tag = f"pool-probe-{uuid.uuid4().hex[:10]}"
    target = args.output / name
    target.mkdir()
    core = EnvRouterCore(
        {
            "node_policy": "cpu_only",
            "slot_ttl_s": 120,
            "units": [{"unit_id": tag, "node_ip": "local", "cpu_quota": 2, "memory_mb": 256, "max_containers": 2}],
        }
    )

    async def release(lease_id):
        await core.release(lease_id)
        await core.acknowledge_reaped("local", lease_id)

    facade = SimpleNamespace(
        **{
            method: SimpleNamespace(remote=getattr(core, method))
            for method in ("try_admit", "heartbeat", "cancel_wait")
        },
        release=SimpleNamespace(remote=release),
    )
    client = EnvServiceClient(facade, "local", poll_interval_s=0.05, max_poll_interval_s=0.1)
    demand = EnvDemand(1, 128, False, 0)
    environments, records = [], []
    slots = []

    def build(key, lease):
        directory = target / key
        directory.mkdir()
        environment = EnvWorkerEnvironment(
            environment_dir=directory,
            environment_name=key,
            session_id=key,
            actor_id=tag,
            trial_paths=TrialPaths(directory / "trial"),
            task_env_config=EnvironmentConfig(docker_image=args.image, cpus=1, memory_mb=128),
            network_policy=NetworkPolicy(network_mode="no-network"),
            lease_labels={"psrl.env_lease": lease.lease_id, "psrl.env_unit": lease.unit_id},
        )
        environments.append(environment)
        return environment

    async def reset(environment):
        await execute(environment, RESET)

    def factory(key):
        slot = ManagedEnvironmentSlot(key, client=client, demand=demand, build_environment=build, reset_task=reset)
        slots.append(slot)
        return slot

    pool = EnvironmentPool(factory, max_size=3, warm_size=1, operation_timeout_s=30)

    async def task(environment, index):
        assert len(core._ledger._leases) <= 2, "Host admission must remain bounded."
        source = (
            "import pathlib,json; p=pathlib.Path('/tmp/pool-task'); "
            "assert not p.exists(), 'Previous trajectory leaked state'; p.mkdir(); "
            f"(p/'checkpoint.json').write_text(json.dumps({{'task':{index}, 'value':{index * index}}}))"
        )
        await execute(environment, source)
        await asyncio.sleep(0.02)
        answer = await execute(
            environment,
            (
                "import json,pathlib; value=json.loads(pathlib.Path('/tmp/pool-task/checkpoint.json').read_text()); "
                f"assert value == {{'task':{index}, 'value':{index * index}}}; print(json.dumps(value,sort_keys=True))"
            ),
        )
        records.append(
            {"task": index, "answer": json.loads(answer), "container": await environment._gpu_container_id()}
        )

    async def run_one(index):
        if name == "reuse":
            async with pool.session(timeout_s=60) as slot:
                await task(slot.environment, index)
        else:
            key = f"{tag}-{index}"
            handle = await client.acquire(key, demand, max_wait_s=60)
            environment = None
            try:
                environment = build(key, handle.lease)
                await environment.start()
                await task(environment, index)
            finally:
                if environment is not None:
                    await environment.stop()
                await handle.release()

    started = time.monotonic()
    evidence = {
        "scope": "Real CPU Docker and in-process EnvRouterCore, zero GPU commands and policy steps",
        "tag": tag,
    }
    try:
        if name == "reuse":
            await pool.warm()
            evidence["after_warm"] = pool.snapshot()
        evidence["setup_s"] = time.monotonic() - started
        for begin in (0, 3):
            results = await asyncio.gather(
                *(run_one(index) for index in range(begin, begin + 3)), return_exceptions=True
            )
            errors = [result for result in results if isinstance(result, Exception)]
            if errors:
                raise ExceptionGroup("Controlled container tasks failed.", errors)
        evidence["before_cleanup"] = pool.snapshot()
        evidence["resident_leases_before_cleanup"] = len(core._ledger._leases)
        evidence["work_end_s"] = time.monotonic() - started
    finally:
        await pool.close(timeout_s=60)
        if core._reaper:
            core._reaper.cancel()
            await asyncio.gather(core._reaper, return_exceptions=True)
        evidence["total_s"] = time.monotonic() - started
        evidence["records"] = sorted(records, key=lambda row: row["task"])
        evidence["containers_created"] = len(environments)
        evidence["leases_after_cleanup"] = len(core._ledger._leases)
        evidence["remaining_containers"] = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"label=psrl.actor_id={tag}"],
            text=True,
            timeout=10,
        ).strip()
        (target / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    assert len(records) == 6 and not evidence["remaining_containers"] and not evidence["leases_after_cleanup"]
    return evidence


async def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        Path("psrl/workers/env_service/environment_pool.py"),
        Path("psrl/workers/env_service/managed_execution.py"),
        Path("psrl/workers/env_service/gpu_jobs.py"),
        Path("psrl/workers/env_service/client.py"),
        Path("psrl/workers/env_service/router.py"),
        Path("psrl/workers/env_service/ledger.py"),
        Path("psrl/workers/env_worker/harbor.py"),
        Path("psrl/workers/env_worker/worker.py"),
    ]
    manifest = {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        "python": sys.executable,
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "image": subprocess.check_output(
            ["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True
        ).strip(),
        "budget": "240 seconds, at most two 1 CPU / 128 MiB containers, zero GPU devices",
        "protocol": "6 trajectories per arm, each writes then verifies a checkpoint, 12 CPU task commands per arm",
    }
    snapshot = args.output / "sources"
    snapshot.mkdir()
    for path in sources:
        (snapshot / path.name).write_bytes(path.read_bytes())
    (args.output / "tracked-runtime.patch").write_bytes(
        subprocess.check_output(
            [
                "git",
                "diff",
                "HEAD",
                "--",
                "psrl/workers/env_service",
                "psrl/workers/env_worker",
            ]
        )
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    arms = {name: await run_arm(args, name) for name in ("fresh", "reuse")}
    assert [row["answer"] for row in arms["fresh"]["records"]] == [row["answer"] for row in arms["reuse"]["records"]]
    assert arms["fresh"]["containers_created"] == 6 and arms["reuse"]["containers_created"] == 2
    assert manifest["sources"] == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    (args.output / "comparison.json").write_text(json.dumps(arms, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {key: arm[key] for key in ("total_s", "containers_created", "leases_after_cleanup")}
                for name, arm in arms.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, type=Path)
    asyncio.run(asyncio.wait_for(main(parser.parse_args()), 240))
