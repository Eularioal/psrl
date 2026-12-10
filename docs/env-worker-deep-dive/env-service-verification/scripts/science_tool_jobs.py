"""Keep Science actions alive across rollout-worker migration within one service lifetime."""

import asyncio
import json
import time
import uuid


class ScienceToolJobs:
    """Own bounded, idempotent actions independently of their RPC waiters."""

    def __init__(self, execute, *, timeout_s=1500, max_actions=4096):
        self.execute = execute
        self.timeout_s = timeout_s
        self.max_actions = max_actions
        self.jobs = {}
        self.finished = set()
        self.closing = False
        self.events = []

    def submit(self, request):
        task_id, mode = request["task_id"], request["mode"]
        if uuid.UUID(hex=task_id).hex != task_id or mode not in ("train", "verify"):
            raise ValueError("Invalid portable Science action identity.")
        if self.closing or task_id in self.finished:
            raise RuntimeError("Science trajectory is already closed.")
        key = f"{task_id}:{mode}"
        payload = {k: request[k] for k in ("task_id", "mode", "benchmark", "epochs", "learning_rate")}
        signature = json.dumps(payload, sort_keys=True, allow_nan=False)
        if key in self.jobs:
            if self.jobs[key]["signature"] != signature:
                raise ValueError("An existing Science action has different arguments.")
            self.events.append(dict(event="reattach", key=key, at=time.time()))
        else:
            if len(self.jobs) >= self.max_actions:
                raise RuntimeError("Science action receipt budget exhausted.")
            if mode == "verify":
                previous = self.jobs.get(f"{task_id}:train")
                if previous is None or previous["state"] != "completed":
                    raise RuntimeError("Verification requires a completed training action.")
            row = dict(signature=signature, state="pending", created_at=time.time())
            self.jobs[key] = row
            row["task"] = asyncio.create_task(self._run(key, payload))
            self.events.append(dict(event="submit", key=key, at=time.time()))
        return self.status(key)

    async def _run(self, key, payload):
        row = self.jobs[key]
        try:
            async with asyncio.timeout(self.timeout_s):
                row["result"] = await self.execute(dict(method="tool", **payload))
            row["state"] = "completed"
        except asyncio.CancelledError:
            row.update(state="cancelled", failure="Service shutdown cancelled the action.")
            raise
        except Exception as error:
            row.update(state="failed", failure=repr(error))
        finally:
            row["finished_at"] = time.time()
            self.events.append(dict(event=row["state"], key=key, at=row["finished_at"]))

    def status(self, key):
        row = self.jobs[key]
        return {"key": key, **{k: v for k, v in row.items() if k not in ("task", "signature")}}

    def finish(self, task_id):
        rows = [self.jobs.get(f"{task_id}:{mode}") for mode in ("train", "verify")]
        if any(row is None or row["state"] != "completed" for row in rows):
            raise RuntimeError("Trajectory finish requires both completed tool actions.")
        self.finished.add(task_id)

    async def close(self):
        self.closing = True
        tasks = [row["task"] for row in self.jobs.values()]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=60)
            if pending:
                raise TimeoutError("Science actions did not acknowledge service shutdown.")
            await asyncio.gather(*tasks, return_exceptions=True)


async def portable_tool(rpc, path, task, mode, draining, *, timeout_s=1500, poll_s=0.2):
    """Return a result or a migration boundary while the service retains execution."""
    if draining():
        return None
    async with asyncio.timeout(timeout_s):
        row = await rpc(path, "tool_submit", timeout=10, task_id=task["id"], mode=mode,
                        benchmark=task["benchmark"], epochs=task["epochs"],
                        learning_rate=task["learning_rate"])
        while True:
            if row["state"] == "completed":
                return row["result"]
            if row["state"] != "pending":
                raise RuntimeError(row.get("failure", "Science action failed."))
            if draining():
                return None
            await asyncio.sleep(poll_s)
            row = await rpc(path, "tool_status", timeout=10, key=row["key"])
