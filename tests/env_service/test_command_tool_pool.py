"""Check command borrowing, task serialization and cancellation across pooled slots."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from psrl.workers.env_service.command_tool_pool import CommandToolPool
from psrl.workers.env_service.environment_pool import EnvironmentPool


def make_pool(size=2):
    resources = []

    def factory(key):
        slot = SimpleNamespace(key=key, start=AsyncMock(), reset=AsyncMock(), stop=AsyncMock())
        resources.append(slot)
        return slot

    pool = EnvironmentPool(factory, max_size=size, warm_size=size, operation_timeout_s=1)
    return pool, CommandToolPool(pool), resources


@pytest.mark.asyncio
async def test_other_task_uses_slot_while_first_waits_for_next_command(tmp_path):
    pool, executor, resources = make_pool(1)
    await pool.warm()
    checkpoint = tmp_path / "a"

    async def train(slot):
        checkpoint.write_text("task-a-state")
        return slot.key

    first = await executor.run("a", train)
    assert pool.snapshot() == {"idle": 1}
    other = await executor.run("b", lambda slot: asyncio.sleep(0, result=slot.key))

    async def verify(slot):
        assert checkpoint.read_text() == "task-a-state"
        return slot.key

    assert first == other == await executor.run("a", verify)
    assert len(resources) == 1
    assert not executor._lanes
    await pool.close()


@pytest.mark.asyncio
async def test_same_task_serializes_without_blocking_other_task():
    pool, executor, _ = make_pool()
    first_started, first_release, other_started, second_started = (asyncio.Event() for _ in range(4))

    async def first(slot):
        first_started.set()
        await first_release.wait()

    async def second(slot):
        second_started.set()

    async def other(slot):
        other_started.set()

    a = asyncio.create_task(executor.run("a", first))
    await first_started.wait()
    b = asyncio.create_task(executor.run("a", second))
    c = asyncio.create_task(executor.run("b", other))
    await asyncio.wait_for(other_started.wait(), 1)
    assert not second_started.is_set()
    first_release.set()
    await asyncio.gather(a, b, c)
    assert second_started.is_set()
    assert not executor._lanes
    await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_twice", [False, True])
async def test_cancelled_command_holds_task_lane_through_container_deletion(cancel_twice):
    pool, executor, resources = make_pool()
    await pool.warm()
    entered, stopped, allow_delete, next_started = (asyncio.Event() for _ in range(4))

    async def deleting():
        stopped.set()
        await allow_delete.wait()

    async def first(slot):
        slot.stop.side_effect = deleting
        entered.set()
        await asyncio.Event().wait()

    async def next_command(slot):
        next_started.set()

    running = asyncio.create_task(executor.run("a", first))
    await entered.wait()
    running.cancel()
    await stopped.wait()
    if cancel_twice:
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    next_task = asyncio.create_task(executor.run("a", next_command))
    await asyncio.sleep(0)
    assert not next_started.is_set()
    allow_delete.set()
    with pytest.raises(asyncio.CancelledError):
        await running
    await asyncio.wait_for(next_task, 1)
    assert resources[0].stop.await_count == 1
    assert not executor._lanes
    await pool.close()


@pytest.mark.asyncio
async def test_admission_timeout_does_not_interrupt_owner_or_leak_task_lane():
    pool, executor, _ = make_pool(1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def first(slot):
        entered.set()
        await release.wait()

    running = asyncio.create_task(executor.run("a", first))
    await entered.wait()
    with pytest.raises(TimeoutError):
        await executor.run("a", AsyncMock(), wait_timeout_s=.01)
    with pytest.raises(TimeoutError):
        await executor.run("b", AsyncMock(), wait_timeout_s=.01)
    assert not running.done()
    release.set()
    await running
    assert not executor._lanes
    await pool.close()


@pytest.mark.asyncio
async def test_execution_timeout_retires_the_slot():
    pool, executor, resources = make_pool(1)
    with pytest.raises(TimeoutError):
        await executor.run("a", lambda slot: asyncio.Event().wait(), execution_timeout_s=.01)
    assert resources[0].stop.await_count == 1
    assert not executor._lanes
    assert pool.snapshot() == {}
    await pool.close()


@pytest.mark.parametrize("change", ["checkpoint", "task", "protocol"])
def test_science_artifact_contract_rejects_stale_or_wrong_state(tmp_path, change):
    import importlib.util
    from pathlib import Path

    source = Path(__file__).parents[2] / (
        "docs/env-worker-deep-dive/env-service-verification/scripts/compare_science_environment_pool.py"
    )
    spec = importlib.util.spec_from_file_location("pool_comparison", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "artifact").mkdir()
    checkpoint = tmp_path / "artifact/model.pt"
    checkpoint.write_bytes(b"task-a-weights")
    task, settings = {"id": "a"}, {"protocol_digest": "code-and-data-v1"}
    module.seal_or_check_artifact(tmp_path, task, settings, "train")
    module.check_artifact(tmp_path, task, settings)
    if change == "checkpoint":
        checkpoint.write_bytes(b"task-b-weights")
    elif change == "task":
        task = {"id": "b"}
    else:
        settings = {"protocol_digest": "code-and-data-v2"}
    with pytest.raises(RuntimeError, match="identity or content"):
        module.check_artifact(tmp_path, task, settings)


@pytest.mark.asyncio
async def test_failed_deletion_blocks_commands_until_pool_cleanup():
    pool, executor, resources = make_pool()
    await pool.warm()

    async def fail(slot):
        slot.stop.side_effect = RuntimeError("deletion pending")
        raise RuntimeError("tool failed")

    with pytest.raises(RuntimeError, match="tool failed"):
        await executor.run("a", fail)
    assert pool.snapshot().get("quarantined") == 1
    operation = AsyncMock()
    for task in ("a", "b"):
        with pytest.raises(RuntimeError, match="quarantined"):
            await executor.run(task, operation)
    operation.assert_not_awaited()
    resources[0].stop.side_effect = None
    await pool.close()
    assert pool.snapshot() == {}
