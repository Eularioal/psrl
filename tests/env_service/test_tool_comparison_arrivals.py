"""Check that the tool comparison exposes queueing to each independent backend."""

import ast
import asyncio
import time
from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_all_trajectories_arrive_before_first_tool_completes():
    source = Path(__file__).parents[2] / (
        "docs/env-worker-deep-dive/env-service-verification/scripts/compare_rlinf_science_tools.py"
    )
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "run_tasks")
    namespace = {"asyncio": asyncio, "time": time}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    arrived = set()
    completed = set()
    ready = asyncio.Event()

    async def execute(worker, task, mode, submitted_at):
        if mode == "train":
            arrived.add(task)
            if len(arrived) == 4:
                ready.set()
            await ready.wait()
            completed.add(task)
        else:
            assert task in completed
        return {"task": task, "mode": mode, "submitted_at": submitted_at}

    async with asyncio.timeout(2):
        result = await namespace["run_tasks"]({"tasks": 4}, [0, 1], execute)
    assert len(result["commands"]) == 8
    assert len(arrived) == 4
