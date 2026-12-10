"""Exercise migration during side effects and episode retention across pooled commands."""

import asyncio
import pickle
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from psrl.workers.env_service.gpu_execution import GpuExecutionBackend  # noqa: E402
from science_episode_pool import EpisodePooledOwners  # noqa: E402
from science_multiturn_state import ScienceTrajectory  # noqa: E402
from science_tool_jobs import ScienceToolJobs, portable_tool  # noqa: E402

TASK = dict(id="a" * 32, benchmark="imageClassificationCifar10", epochs=32, learning_rate=0.001)


def request(mode="train", **changes):
    return dict(task_id=TASK["id"], mode=mode, **{k: v for k, v in TASK.items() if k != "id"}, **changes)


def test_migration_reattaches_pending_tool_without_duplicate_side_effect():
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        executions = []
        draining = False

        async def execute(payload):
            executions.append(payload["mode"])
            entered.set()
            await release.wait()
            return {"result": {"updates": 3, "reward": 0.5}}

        jobs = ScienceToolJobs(execute)

        async def rpc(path, method, **payload):
            return jobs.submit(payload) if method == "tool_submit" else jobs.status(payload["key"])

        async def tool(task, mode):
            return await portable_tool(rpc, "unused", task, mode, lambda: draining, poll_s=0.001)

        async def generate(ids, remaining):
            return [2], True

        state = ScienceTrajectory(dict(TASK), [1], 4, stage=1, requests=1)
        advance = dict(tool=tool, generate=generate, encode=lambda _: [3],
                       decode=lambda _: "", draining=lambda: draining)
        old = asyncio.create_task(state.advance(**advance))
        await entered.wait()
        draining = True
        assert await asyncio.wait_for(old, 1) is False
        assert state.stage == 1 and not state.tools
        assert jobs.status(TASK["id"] + ":train")["state"] == "pending"
        state = pickle.loads(pickle.dumps(state))
        draining = False
        moved = asyncio.create_task(state.advance(**advance))
        await asyncio.sleep(0.005)
        release.set()
        assert await moved is True
        assert executions == ["train", "verify"]
        assert len(state.tools) == 2 and state.requests == 3 and state.migrations == 1
        jobs.finish(TASK["id"])
        with pytest.raises(RuntimeError, match="closed"):
            jobs.submit(request())
        await jobs.close()
    asyncio.run(scenario())


def test_episode_execution_uses_admitted_gpu_over_inherited_container_device():
    from psrl.workers.env_service.gpu_execution import EpisodeGpuReservation
    from psrl.workers.env_service.managed_execution import ManagedGpuExecution

    class Policy(EpisodeGpuReservation):
        async def acquire(self, container_id, record, tag):
            record["gpu_uuids"] = ["GPU-admitted"]

    class Environment(ManagedGpuExecution):
        async def _gpu_container_id(self):
            return "container"

        async def _run_gpu_process(self, job, **options):
            return options["env"]

    async def scenario():
        environment = Environment()
        environment._init_gpu_execution(None)
        environment._execution_backend = GpuExecutionBackend(Policy("router", "lease"))
        result = await environment.exec_gpu("probe", env={"CUDA_VISIBLE_DEVICES": "GPU-wrong", "KEEP": "yes"})
        assert result == {"CUDA_VISIBLE_DEVICES": "GPU-admitted", "KEEP": "yes"}
    asyncio.run(scenario())


def test_job_errors_conflicts_shutdown_and_disconnected_waiter():
    async def scenario():
        hold = asyncio.Event()

        async def execute(payload):
            await hold.wait()
            raise ValueError("actual command failed")

        jobs = ScienceToolJobs(execute)
        key = jobs.submit(request())["key"]
        jobs.submit(request())
        with pytest.raises(ValueError, match="different arguments"):
            jobs.submit({**request(), "epochs": 2})
        with pytest.raises(RuntimeError, match="completed"):
            jobs.submit(request("verify"))
        with pytest.raises(RuntimeError, match="completed"):
            jobs.finish(TASK["id"])
        hold.set()
        await jobs.jobs[key]["task"]
        assert "actual command failed" in jobs.status(key)["failure"]
        assert jobs.submit(request())["state"] == "failed"
        await jobs.close()
        hold.clear()
        jobs = ScienceToolJobs(execute)
        key = jobs.submit(request())["key"]
        await asyncio.sleep(0)
        await jobs.close()
        assert jobs.status(key)["state"] == "cancelled"
    asyncio.run(scenario())


def test_episode_holds_one_grant_then_reuses_container_for_next_trajectory():
    async def scenario():
        calls, events = [], []

        class Grant:
            mode, router_name, lease_id = "command", "router", "lease"

            async def acquire(self, container, record, tag):
                calls.append(("acquire", record["request_id"]))
                record.update(epoch=len(calls), unit_id="gpu-4", node_ip="node", gpu_indices=[4],
                              gpu_uuids=["GPU-four"], admitted_at=1)

            async def wait_return(self, record):
                calls.append(("return", record["request_id"]))
                record.update(capacity_released=True)

        backend = GpuExecutionBackend(Grant())
        owner = SimpleNamespace(environment=SimpleNamespace(_backend=lambda: backend))

        class Pool:
            @asynccontextmanager
            async def session(self, **kwargs):
                calls.append(("checkout", None))
                yield owner
                calls.append(("checkin", None))

        async def reset(env):
            pass

        async def operation(owner):
            async def run():
                return 1

            async def container():
                return "same-container"

            await backend.execute(run, container, timeout_sec=1, wait_timeout_sec=1)
            return dict(backend.last_record)

        pool = EpisodePooledOwners(Pool(), reset, events)
        first = await pool.run("first", operation, wait_timeout_s=1, execution_timeout_s=1)
        second = await pool.run("first", operation, wait_timeout_s=1, execution_timeout_s=1)
        assert first["phase_request_id"] == second["phase_request_id"]
        assert first["gpu_indices"] == second["gpu_indices"] == [4]
        assert not first["capacity_released"] and not second["capacity_released"]
        assert [x[0] for x in calls] == ["checkout", "acquire"]
        await pool.finish("first")
        await pool.run("next", operation, wait_timeout_s=1, execution_timeout_s=1)
        await pool.finish("next")
        assert [x[0] for x in calls] == ["checkout", "acquire", "return", "checkin"] * 2
        assert len(events) == 2 and not pool.owners
    asyncio.run(scenario())
