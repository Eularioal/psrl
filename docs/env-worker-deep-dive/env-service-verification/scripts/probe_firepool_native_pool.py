"""Verify independent warm worker lifecycle and quota recall on real CPU containers."""

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path
from uuid import uuid4

from firepool_native_pool import DockerWorkers, Job, KubernetesWorkers, WarmPool, command


async def drive(pool, future, spare=0):
    while not future.done():
        await pool.tick(spare)
        await asyncio.sleep(0.025)
    result = future.result()
    if result["state"] != "succeeded":
        raise AssertionError(f"Expected a successful command, got {result!r}.")
    return result


async def verify_reuse(runtime):
    pool = WarmPool(runtime, base=1, ceiling=1, floor=1)
    try:
        train = await drive(pool, pool.submit(Job(
            "train", "alice", "session-1", ("python3", "-c",
                "from pathlib import Path\n"
                "import subprocess\n"
                "Path('candidate').write_bytes(Path('data').read_bytes().upper())\n"
                "Path('/dev/shm/stale').touch()\n"
                "subprocess.Popen(['sleep', '30'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
                "stderr=subprocess.DEVNULL, start_new_session=True)\n"),
            inputs={"data": b"same benchmark payload"}, outputs=("candidate",),
        )))
        artifact = base64.b64decode(train["outputs"]["candidate"])
        verify = await drive(pool, pool.submit(Job(
            "verify", "alice", "session-1", ("python3", "-c",
                "from pathlib import Path\n"
                "assert not Path('data').exists() and not Path('/dev/shm/stale').exists()\n"
                "assert not any((p / 'comm').read_text().strip() == 'sleep' "
                "for p in Path('/proc').iterdir() if p.name.isdecimal() and (p / 'comm').exists())\n"
                "print(int(Path('candidate').read_bytes() == b'SAME BENCHMARK PAYLOAD'))\n"),
            inputs={"candidate": artifact},
        )))
        assert verify["worker"] == train["worker"] and verify["stdout"].strip() == "1"
        other = pool.submit(Job("other-owner", "bob", "session-1", ("python3", "-c", "print('bob')")))
        await pool.tick(0)
        assert not other.done() and not any(event.get("job") == "other-owner" and event["event"] == "assigned"
                                           for event in pool.events)
        boundary = await drive(pool, pool.submit(Job(
            "next-tag", "alice", "session-2", ("python3", "-c", "print('alice')"),
        )))
        assert boundary["worker"] == train["worker"]
        assert boundary["worker"] not in pool.workers
        second = await drive(pool, other)
        assert second["worker"] != train["worker"]
        return {"same_worker": train["worker"], "different_caller_worker": second["worker"], "reward": 1}
    finally:
        await pool.close()


async def wait_for_marker(pool, worker):
    while True:
        await pool.tick(1)
        try:
            await command("docker", "exec", worker, "test", "-f", "/work/begun", timeout_s=3)
            return
        except RuntimeError:
            await asyncio.sleep(0.025)


async def wait_for_assignment(pool, job, spare):
    while True:
        await pool.tick(spare)
        match = next((event for event in pool.events if event["event"] == "assigned" and event["job"] == job), None)
        if match is not None:
            return match
        await asyncio.sleep(0.025)


async def verify_recall(runtime):
    pool = WarmPool(runtime, base=1, ceiling=2, floor=1, owner_hold_s=0.15,
                    quota_poll_s=0.12, recall_s=0.18)
    try:
        protected = pool.submit(Job("protected", "alice", "session-1",
                                    ("python3", "-c", "import time; time.sleep(6)")))
        first = await asyncio.wait_for(wait_for_assignment(pool, "protected", 0), 10)
        assert not first["borrowed"]
        borrowed = pool.submit(Job(
            "recall", "bob", "session-1", ("python3", "-c",
                "from pathlib import Path\n"
                "import os, time\n"
                "Path('begun').touch()\n"
                "time.sleep(12 if os.environ['FIREPOOL_ATTEMPT'] == '1' else 0.1)\n"
                "print('done')\n"),
            retry_on_recall=True,
        ))
        assignment = await asyncio.wait_for(wait_for_assignment(pool, "recall", 1), 10)
        assert assignment["borrowed"]
        worker = assignment["worker"]
        await asyncio.wait_for(wait_for_marker(pool, worker), 7)
        started = time.monotonic()
        result = await drive(pool, borrowed)
        assert protected.done() and protected.result()["state"] == "succeeded"
        assert result["attempts"] == 2 and not result["borrowed"]
        assert result["worker"] != worker and result["stdout"].strip() == "done"
        assert sum(event["event"] == "preempted" for event in pool.events) == 1
        assert worker not in pool.workers
        return {
            "removed_borrowed_worker": worker, "retry_worker": result["worker"],
            "attempts": result["attempts"], "completed_after_quota_change_s": round(time.monotonic() - started, 3),
            "events": pool.events,
        }
    finally:
        await pool.close()


async def run(image):
    run_id = uuid4().hex
    image_id = (await command("docker", "image", "inspect", "--format", "{{.Id}}", image)).decode().strip()
    runtime = DockerWorkers(image_id, run_id)
    # The manifest and delete selector use the same labels.
    example = KubernetesWorkers(image, "benchmark", run_id, gpu_resource="nvidia.com/gpu").pod("firepool-probe")
    assert example["metadata"]["labels"]["firepool-worker"] == "firepool-probe"
    assert example["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"
    async with asyncio.timeout(50):
        reuse = await verify_reuse(runtime)
        recall = await verify_recall(runtime)
    remaining = await command("docker", "ps", "-aq", "--filter", f"label=external.firepool.study={run_id}")
    assert not remaining.strip()
    return {
        "scope": "Actual isolated CPU containers with synthetic slot quota. Kubernetes manifest checked locally.",
        "image_id": image_id, "run_id": run_id, "reuse": reuse, "recall": recall, "remaining_containers": [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="python:3.11-slim")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(asyncio.run(run(args.image)), indent=2) + "\n")
