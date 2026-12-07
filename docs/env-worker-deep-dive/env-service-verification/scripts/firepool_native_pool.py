"""Run an independent single-slot warm pool for the Firepool reproduction study."""

import asyncio
import base64
import json
import math
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from uuid import uuid4

IDLE = """
import os, signal
def reap(*_):
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass
signal.signal(signal.SIGCHLD, reap)
signal.signal(signal.SIGTERM, lambda *_: exit(0))
while True:
    signal.pause()
"""

RUN = """
import base64, json, os, subprocess, sys
from pathlib import Path
work = Path("/work")
payload = json.load(sys.stdin)
for name, content in payload["inputs"].items():
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(content, validate=True))
environment = os.environ | {
    "HOME": str(work), "TMPDIR": str(work), "FIREPOOL_ATTEMPT": str(payload["attempt"]),
}
result = subprocess.run(
    payload["argv"], cwd=work, env=environment, stdin=subprocess.DEVNULL,
    capture_output=True, text=True, errors="replace", timeout=payload["timeout_s"],
)
outputs = {}
if result.returncode == 0:
    for name in payload["outputs"]:
        path = (work / name).resolve(strict=True)
        if not path.is_relative_to(work) or not path.is_file():
            raise RuntimeError("Invalid output path.")
        outputs[name] = base64.b64encode(path.read_bytes()).decode("ascii")
print(json.dumps({
    "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr, "outputs": outputs,
}))
"""

RESET = """
import os, shutil, signal, time
from pathlib import Path
def processes():
    return {
        int(item.name) for item in Path("/proc").iterdir()
        if item.name.isdecimal() and int(item.name) not in (1, os.getpid())
    }
deadline = time.monotonic() + 2
while pids := processes():
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if time.monotonic() >= deadline:
        raise RuntimeError("The worker still contains job processes.")
    time.sleep(0.02)
for mount in ("/work", "/dev/shm"):
    for item in Path(mount).iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()
"""


@dataclass(frozen=True)
class Job:
    id: str
    owner: str
    tag: str
    argv: tuple[str, ...]
    queue: str = "default"
    inputs: dict[str, bytes] = field(default_factory=dict)
    outputs: tuple[str, ...] = ()
    timeout_s: float = 30
    retry_on_recall: bool = False

    def __post_init__(self):
        if not (self.id and self.owner and self.tag and self.queue and self.argv):
            raise ValueError("Jobs require an identity, owner, reuse tag, queue, and command.")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("The job timeout must be finite and positive.")
        for name in (*self.inputs, *self.outputs):
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or not path.parts or str(path) != name:
                raise ValueError(f"Invalid job path {name!r}.")


async def command(*argv, stdin=None, timeout_s=30):
    process = await asyncio.create_subprocess_exec(
        *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(stdin), timeout_s)
    except (TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await process.wait()
        raise
    if process.returncode:
        raise RuntimeError(f"{argv[0]} {argv[1]} exited {process.returncode}: {stderr.decode(errors='replace')}")
    return stdout


class DockerWorkers:
    """Use real single-container CPU workers for bounded local validation."""

    def __init__(self, image, run_id):
        self.image = image
        self.run_id = run_id

    async def create(self, worker, borrowed):
        await command(
            "docker", "run", "--detach", "--pull=never", "--name", worker,
            "--label", f"external.firepool.study={self.run_id}",
            "--label", f"external.firepool.borrowed={str(borrowed).lower()}", "--network", "none",
            "--read-only", "--tmpfs", "/work:rw,size=32m", "--memory", "256m", "--cpus", "0.5",
            "--pids-limit", "64", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            self.image, "python3", "-c", IDLE,
        )

    async def execute(self, worker, payload, timeout_s):
        return await command("docker", "exec", "-i", worker, "python3", "-c", RUN,
                             stdin=payload, timeout_s=timeout_s)

    async def reset(self, worker):
        await command("docker", "exec", worker, "python3", "-c", RESET, timeout_s=5)

    async def delete(self, worker):
        found = await command("docker", "ps", "-aq", "--filter", f"name=^/{worker}$",
                              "--filter", f"label=external.firepool.study={self.run_id}")
        if found.strip():
            await command("docker", "rm", "-f", found.decode().strip())


class KubernetesWorkers:
    """Run single-container workers as Pods in an existing Kubernetes namespace."""

    def __init__(self, image, namespace, run_id, *, gpu_resource=None):
        self.image = image
        self.namespace = namespace
        self.run_id = run_id
        self.gpu_resource = gpu_resource

    def pod(self, worker, *, borrowed=False):
        limits = {"cpu": "1", "memory": "512Mi"}
        if self.gpu_resource:
            limits[self.gpu_resource] = "1"
        return {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": worker,
                "labels": {
                    "external.firepool.study": self.run_id, "firepool-worker": worker,
                    "external.firepool.borrowed": str(borrowed).lower(),
                },
            },
            "spec": {
                "restartPolicy": "Never", "automountServiceAccountToken": False,
                "containers": [{
                    "name": "worker", "image": self.image, "imagePullPolicy": "IfNotPresent",
                    "command": ["python3", "-c", IDLE], "resources": {"limits": limits},
                    "securityContext": {
                        "readOnlyRootFilesystem": True, "allowPrivilegeEscalation": False,
                        "capabilities": {"drop": ["ALL"]},
                    },
                    "volumeMounts": [{"name": "work", "mountPath": "/work"}],
                }],
                "volumes": [{"name": "work", "emptyDir": {}}],
            },
        }

    async def kubectl(self, *args, **kwargs):
        return await command("kubectl", "--namespace", self.namespace, *args, **kwargs)

    async def create(self, worker, borrowed):
        await self.kubectl("create", "-f", "-", stdin=json.dumps(self.pod(worker, borrowed=borrowed)).encode())
        await self.kubectl("wait", "--for=condition=Ready", f"pod/{worker}", "--timeout=120s", timeout_s=125)

    async def execute(self, worker, payload, timeout_s):
        return await self.kubectl("exec", "-i", worker, "--", "python3", "-c", RUN,
                                  stdin=payload, timeout_s=timeout_s)

    async def reset(self, worker):
        await self.kubectl("exec", worker, "--", "python3", "-c", RESET, timeout_s=8)

    async def delete(self, worker):
        await self.kubectl("delete", "pod", "--ignore-not-found=true",
                           f"--selector=external.firepool.study={self.run_id},firepool-worker={worker}",
                           "--wait=true", "--timeout=60s", timeout_s=65)


@dataclass
class Worker:
    name: str
    borrowed: bool
    owner: str | None = None
    tag: str | None = None
    queue: str | None = None
    held_until: float = 0
    starting: asyncio.Task | None = None
    active: "Attempt | None" = None


@dataclass
class Attempt:
    job: Job
    number: int
    submitted: float
    ready: asyncio.Future
    process: asyncio.Task | None = None
    retire: bool = False
    start: float = 0


class WarmPool:
    """Run jobs using caller affinity, queue capacity, and separate quota recall."""

    def __init__(self, runtime, *, base, ceiling, floor=0, owner_hold_s=60,
                 quota_poll_s=10, recall_s=15):
        if not 0 <= floor <= base <= ceiling or ceiling == 0:
            raise ValueError("The warm floor, guaranteed capacity, and ceiling must be ordered.")
        if not all(math.isfinite(x) and x > 0 for x in (owner_hold_s, quota_poll_s, recall_s)):
            raise ValueError("The hold, poll, and recall intervals must be finite and positive.")
        self.runtime = runtime
        self.base = base
        self.ceiling = ceiling
        self.floor = floor
        self.owner_hold_s = owner_hold_s
        self.quota_poll_s = quota_poll_s
        self.recall_s = recall_s
        self.workers = {}
        self.queue = deque()
        self.borrow_limit = 0
        self.next_quota = self.next_recall = -math.inf
        self.started_at = time.monotonic()
        self.events = []

    def event(self, event, **fields):
        self.events.append({"at_s": round(time.monotonic() - self.started_at, 4), "event": event, **fields})

    def submit(self, job):
        future = asyncio.get_running_loop().create_future()
        self.queue.append(Attempt(job, 1, time.monotonic(), future))
        self.event("submitted", job=job.id)
        return future

    def create(self, borrowed):
        worker = Worker(f"firepool-{uuid4().hex[:16]}", borrowed)
        self.workers[worker.name] = worker
        worker.starting = asyncio.create_task(self.runtime.create(worker.name, borrowed))

    async def delete(self, worker, reason):
        if worker.starting is not None:
            worker.starting.cancel()
            await asyncio.gather(worker.starting, return_exceptions=True)
        await self.runtime.delete(worker.name)
        self.workers.pop(worker.name)
        self.event("worker_deleted", worker=worker.name, reason=reason, borrowed=worker.borrowed)

    async def recall(self, worker):
        attempt = worker.active
        await self.delete(worker, "quota_recall")
        if attempt is None:
            return
        attempt.process.cancel()
        await asyncio.gather(attempt.process, return_exceptions=True)
        self.event("preempted", job=attempt.job.id, worker=worker.name, attempt=attempt.number)
        if attempt.job.retry_on_recall and attempt.number == 1:
            self.queue.appendleft(Attempt(attempt.job, 2, attempt.submitted, attempt.ready))
        else:
            attempt.ready.set_result({"state": "preempted", "attempts": attempt.number})

    async def finish(self, worker):
        attempt = worker.active
        try:
            result = attempt.process.result()
            await self.runtime.reset(worker.name)
            state = "succeeded" if result["exit_code"] == 0 else "failed"
        except (RuntimeError, TimeoutError, ValueError) as error:
            await self.delete(worker, "unclean_attempt")
            attempt.ready.set_result({"state": "failed", "error": repr(error), "attempts": attempt.number})
            return
        if attempt.retire:
            await self.delete(worker, "session_boundary")
        else:
            worker.active = None
            worker.held_until = time.monotonic() + self.owner_hold_s
        attempt.ready.set_result(result | {
            "state": state, "attempts": attempt.number, "worker": worker.name, "borrowed": worker.borrowed,
        })
        self.event("finished", job=attempt.job.id, worker=worker.name, state=state)

    async def execute(self, worker, attempt):
        job = attempt.job
        payload = json.dumps({
            "argv": job.argv, "inputs": {name: base64.b64encode(data).decode() for name, data in job.inputs.items()},
            "outputs": job.outputs, "timeout_s": job.timeout_s, "attempt": attempt.number,
        }).encode()
        return json.loads(await self.runtime.execute(worker.name, payload, job.timeout_s + 5))

    def assign(self, attempt, worker):
        job = attempt.job
        warm = worker.owner is not None
        attempt.retire = warm and (worker.tag != job.tag or worker.queue != job.queue)
        worker.owner, worker.tag, worker.queue = job.owner, job.tag, job.queue
        attempt.start = time.monotonic()
        attempt.process = asyncio.create_task(self.execute(worker, attempt))
        worker.active = attempt
        self.event("assigned", job=job.id, worker=worker.name, warm=warm, borrowed=worker.borrowed,
                   attempt=attempt.number, queue_wait_s=round(attempt.start - attempt.submitted, 4))

    async def tick(self, published_spare):
        now = time.monotonic()
        for worker in list(self.workers.values()):
            if worker.starting is not None and worker.starting.done():
                try:
                    worker.starting.result()
                except (RuntimeError, TimeoutError, OSError):
                    await self.delete(worker, "create_failed")
                    raise
                worker.starting = None
                self.event("worker_ready", worker=worker.name, borrowed=worker.borrowed)
            if worker.active is not None and worker.active.process.done():
                await self.finish(worker)
        if now >= self.next_quota:
            self.borrow_limit = max(0, min(self.ceiling - self.base, published_spare))
            self.next_quota = now + self.quota_poll_s
            self.event("quota", spare=self.borrow_limit)
        borrowed = [w for w in self.workers.values() if w.borrowed]
        borrowed.sort(key=lambda worker: worker.active is not None)
        excess = borrowed[: max(0, len(borrowed) - self.borrow_limit)]
        if now >= self.next_recall:
            for worker in excess:
                await self.recall(worker)
            self.next_recall = now + self.recall_s
        for worker in list(self.workers.values()):
            if worker.active is None and worker.owner is not None and now >= worker.held_until:
                await self.delete(worker, "owner_hold_expired")
        while sum(not worker.borrowed for worker in self.workers.values()) < self.floor:
            self.create(False)
        unassigned = 0
        for _ in range(len(self.queue)):
            attempt = self.queue.popleft()
            idle = [
                worker for worker in self.workers.values()
                if worker.active is None and worker.starting is None and worker not in excess
            ]
            worker = next((w for w in idle if w.owner == attempt.job.owner), None)
            if worker is None:
                worker = next((w for w in idle if w.owner is None), None)
            if worker is not None:
                self.assign(attempt, worker)
                continue
            self.queue.append(attempt)
            unassigned += 1
            if unassigned <= sum(worker.starting is not None for worker in self.workers.values()):
                continue
            guaranteed = sum(not worker.borrowed for worker in self.workers.values())
            if guaranteed < self.base:
                self.create(False)
            elif len(self.workers) - guaranteed < self.borrow_limit:
                self.create(True)

    async def close(self):
        for worker in list(self.workers.values()):
            if worker.active is not None:
                worker.active.process.cancel()
                await asyncio.gather(worker.active.process, return_exceptions=True)
            await self.delete(worker, "pool_close")
