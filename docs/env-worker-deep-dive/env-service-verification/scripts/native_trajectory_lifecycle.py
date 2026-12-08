"""Give native Science adapters fresh containers with explicit trajectory lifetime."""

import asyncio
import json
import subprocess
import time
from pathlib import Path


class AdmissionDeferred(RuntimeError):
    """The author may move a trajectory whose command has not been admitted."""


def ensure_container(worker, task_id):
    folder = Path(worker.settings["output"]) / task_id
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "native-container.json"
    if target.exists():
        return
    worker._native_task_id = task_id
    worker.prepare(worker.gpu)
    row = {"container": worker.container, "task": task_id, "tag": worker.settings["tag"],
           "created_at": time.time(), "lifecycle": "fresh_per_trajectory"}
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(row) + "\n")
    temporary.replace(target)
    worker.container = None


class NativeTrajectorySlots:
    """Bound host resources until the final model response and physical teardown."""

    def __init__(self, settings):
        self.settings = settings
        self.slots = asyncio.Semaphore(settings["trajectory_slots"])
        self.active = set()
        self.finished = set()
        self.pending = {}
        self.deferred = set()
        self.admitted_requests = set()
        self.completed_requests = set()

    async def before(self, payload):
        task = payload["task_id"]
        request = payload["native_request_id"]
        if request in self.deferred:
            self.deferred.remove(request)
            raise AdmissionDeferred("Migration overtook this admission request.")
        if task in self.finished:
            raise RuntimeError("The trajectory has already released its container.")
        if task not in self.active:
            if payload["mode"] != "train":
                raise RuntimeError("The first trajectory command must create its checkpoint.")
            wait = asyncio.create_task(self.slots.acquire())
            self.pending[request] = wait
            try:
                async with asyncio.timeout(self.settings["wait_timeout_s"]):
                    await wait
            except asyncio.CancelledError:
                if request not in self.deferred:
                    raise
                self.deferred.remove(request)
                raise AdmissionDeferred("Move the unadmitted command with its trajectory.") from None
            finally:
                self.pending.pop(request, None)
            self.active.add(task)
        self.admitted_requests.add(request)

    def cancel_wait(self, request):
        if request in self.admitted_requests or request in self.completed_requests:
            return {"deferred": False}
        wait = self.pending.get(request)
        if wait is not None and wait.done():
            return {"deferred": False}
        self.deferred.add(request)
        if wait is not None:
            wait.cancel()
        return {"deferred": True}

    def complete_command(self, request):
        self.admitted_requests.discard(request)
        self.completed_requests.add(request)

    async def finish(self, task):
        if task in self.finished:
            return {"finished": task}
        if task not in self.active:
            raise ValueError("Cannot finish an unknown native trajectory.")
        folder = Path(self.settings["output"]) / task
        record = json.loads((folder / "native-container.json").read_text())
        if record["task"] != task or record["tag"] != self.settings["tag"]:
            raise RuntimeError("Native trajectory teardown has the wrong owner.")
        result = await asyncio.to_thread(
            subprocess.run, ["docker", "rm", "-f", record["container"]],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode:
            raise RuntimeError(f"Native trajectory cleanup failed: {result.stderr!r}.")
        record["removed_at"] = time.time()
        (folder / "native-container.json").write_text(json.dumps(record) + "\n")
        self.active.remove(task)
        self.finished.add(task)
        self.slots.release()
        return {"finished": task}
