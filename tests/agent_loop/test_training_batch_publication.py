"""Exercise production batch waiting at the two asynchronous publication boundaries."""

import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def scenario(publish_at):
    source = Path(__file__).resolve().parents[2] / "psrl/workers/agent_loop/manager.py"
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef)
               and n.name == "PSRL_AgentLoopManager")
    method = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)
                  and n.name == "wait_for_training_batch")
    payload = object()
    value = SimpleNamespace(
        train_data_buffers={}, train_accumulated_buffers={7: {}}, train_accumulated_buffer_size={7: 9},
        ready_entries_per_buffer=10, _train_buffer_waiters={},
        _raise_if_refill_breaker_tripped=lambda: None,
        handle_waiting_buffer=AsyncMock(), _flush_ready_buffer=AsyncMock(),
        ps_manager_handle=SimpleNamespace(ensure_train_buffer_exists=SimpleNamespace(remote=AsyncMock())),
    )
    value.consume_buffer = value.train_data_buffers.pop

    def publish():
        value.train_accumulated_buffers.pop(7, None)
        value.train_accumulated_buffer_size.pop(7, None)
        waiters = value._train_buffer_waiters.pop(7, [])
        if waiters:
            for waiter in waiters:
                waiter.set_result(payload)
        else:
            value.train_data_buffers[7] = payload

    class Lock:
        async def __aenter__(self):
            if publish_at == "acquire":
                publish()

        async def __aexit__(self, *args):
            if publish_at == "release":
                publish()

    namespace = {
        "asyncio": asyncio, "KVBatchMeta": object, "psrl_logger": logging.getLogger(__name__),
        "AsyncBusyPollingRayLock": lambda handle: Lock(),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    value.wait = namespace["wait_for_training_batch"].__get__(value)
    return value, payload


@pytest.mark.parametrize("publish_at", ["acquire", "release"])
def test_publication_during_lock_handoff_delivers_batch_once(publish_at):
    async def run():
        value, payload = scenario(publish_at)
        result = await asyncio.wait_for(value.wait(7), timeout=0.5)
        assert result is payload
        assert not value.train_data_buffers
        assert not value._train_buffer_waiters
        value._flush_ready_buffer.assert_not_called()

    asyncio.run(run())
