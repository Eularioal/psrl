"""Exercise migration while a fresh trajectory waits for bounded host capacity."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

path = (Path(__file__).resolve().parents[2] /
        "docs/env-worker-deep-dive/env-service-verification/scripts/native_trajectory_lifecycle.py")
spec = importlib.util.spec_from_file_location("native_trajectory_lifecycle_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def payload(task, request, mode="train"):
    return {"task_id": task, "native_request_id": request, "mode": mode}


@pytest.mark.asyncio
async def test_migration_unblocks_waiter_without_releasing_live_owner():
    pool = module.NativeTrajectorySlots({"trajectory_slots": 1, "wait_timeout_s": 5})
    await pool.before(payload("A", "A-train"))
    pool.complete_command("A-train")
    waiting = asyncio.create_task(pool.before(payload("B", "B-train")))
    await asyncio.sleep(0)
    assert not waiting.done()
    assert pool.cancel_wait("B-train") == {"deferred": True}
    with pytest.raises(module.AdmissionDeferred):
        await asyncio.wait_for(waiting, 1)
    assert pool.active == {"A"}
    assert pool.slots.locked()
    await pool.before(payload("A", "A-verify", "verify"))
    assert pool.cancel_wait("A-verify") == {"deferred": False}


@pytest.mark.asyncio
async def test_migration_overtakes_socket_submission_without_canceling_replay():
    pool = module.NativeTrajectorySlots({"trajectory_slots": 1, "wait_timeout_s": 5})
    pool.cancel_wait("old-call")
    with pytest.raises(module.AdmissionDeferred):
        await pool.before(payload("A", "old-call"))
    assert not pool.active
    await pool.before(payload("A", "resumed-call"))
    assert pool.active == {"A"}


@pytest.mark.asyncio
async def test_completed_command_cannot_be_retracted():
    pool = module.NativeTrajectorySlots({"trajectory_slots": 1, "wait_timeout_s": 5})
    await pool.before(payload("A", "call"))
    pool.complete_command("call")
    assert pool.cancel_wait("call") == {"deferred": False}


@pytest.mark.asyncio
async def test_deadline_does_not_grant_an_extra_slot():
    pool = module.NativeTrajectorySlots({"trajectory_slots": 1, "wait_timeout_s": .01})
    await pool.before(payload("A", "first"))
    with pytest.raises(TimeoutError):
        await pool.before(payload("B", "second"))
    assert pool.active == {"A"}
    assert not pool.pending
