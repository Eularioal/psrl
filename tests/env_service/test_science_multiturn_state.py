"""Verify Science continuation across generation and tool boundaries."""

import asyncio
import importlib.util
import pickle
import sys
from pathlib import Path

PATH = (Path(__file__).resolve().parents[2]
        / "docs/env-worker-deep-dive/env-service-verification/scripts/science_multiturn_state.py")
SPEC = importlib.util.spec_from_file_location("science_multiturn_state", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def state():
    return MODULE.ScienceTrajectory({"id": "task-a"}, [10, 11], 4)


def test_partial_generation_is_restored_without_repeating_tokens():
    async def exercise():
        item = state()
        calls = []

        async def first(ids, remaining):
            assert ids == [10, 11] and remaining == 4
            return [20, 21], False

        async def tool(task, mode):
            calls.append((task["id"], mode))
            return {"result": {"updates": 4, "reward": 0.5}}

        common = dict(tool=tool, encode=lambda _: [99], decode=lambda _: "0.003", draining=lambda: False)
        assert not await item.advance(generate=first, **common)
        item = pickle.loads(pickle.dumps(item))
        prompts = []

        async def resume(ids, remaining):
            prompts.append((ids.copy(), remaining))
            return [22], True

        assert await item.advance(generate=resume, **common)
        assert prompts[0] == ([10, 11, 20, 21], 2)
        assert item.tokens == [20, 21, 22, 99, 22, 99, 22]
        assert item.mask == [1, 1, 1, 0, 1, 0, 1]
        assert item.requests == 3
        assert calls == [("task-a", "train"), ("task-a", "verify")]
        assert item.task["learning_rate"] == 0.003

    asyncio.run(exercise())


def test_migration_waits_for_running_tool_and_never_repeats_it():
    async def exercise():
        item = state()
        draining = False
        entered, release = asyncio.Event(), asyncio.Event()
        modes = []

        async def generate(ids, remaining):
            return [22], True

        async def tool(task, mode):
            modes.append(mode)
            if mode == "train":
                entered.set()
                await release.wait()
            return {"result": {"updates": 4, "reward": 0.5}}

        common = dict(generate=generate, tool=tool, encode=lambda _: [99],
                      decode=lambda _: "0.001", draining=lambda: draining)
        running = asyncio.create_task(item.advance(**common))
        await entered.wait()
        draining = True
        assert not running.done()
        release.set()
        assert not await running
        assert item.stage == 2 and len(item.tools) == 1
        item = pickle.loads(pickle.dumps(item))
        draining = False
        assert await item.advance(**common)
        assert modes == ["train", "verify"]

    asyncio.run(exercise())


def test_empty_abort_preserves_logical_request_count():
    async def exercise():
        item = state()

        async def empty(ids, remaining):
            return [], False

        async def generate(ids, remaining):
            return [22], True

        async def tool(task, mode):
            return {"result": {"updates": 4, "reward": 0.5}}

        common = dict(tool=tool, encode=lambda _: [99], decode=lambda _: "0.001", draining=lambda: False)
        assert not await item.advance(generate=empty, **common)
        assert await item.advance(generate=generate, **common)
        assert item.requests == 3

    asyncio.run(exercise())
