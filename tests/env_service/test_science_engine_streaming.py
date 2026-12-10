"""Verify the portable generation contract without loading a GPU engine."""

import asyncio
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
NativeEngineBridge = importlib.import_module("science_env_bridge").NativeEngineBridge


def make_bridge(engine=None):
    worker = SimpleNamespace(_async_engine=engine, _rank=1,
                             _tokenizer=SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(32)}),
                             _sampling_params=SimpleNamespace(max_tokens=256, min_tokens=256, allowed_token_ids=None),
                             _cfg=SimpleNamespace(runner=SimpleNamespace(seq_length=4096)))
    bridge = NativeEngineBridge(worker)
    bridge.ready = bridge._gpu_weights_valid = True
    bridge.version = 2
    return bridge


def test_stream_migration_preserves_prefix_and_aborts_source(monkeypatch):
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(CUMULATIVE="cumulative")
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)

    async def run():
        emitted = asyncio.Event()
        aborted = []

        class Engine:
            async def generate(self, **kwargs):
                assert kwargs["prompt"] == {"prompt_token_ids": [10, 11]}
                assert kwargs["sampling_params"].output_kind == "cumulative"
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[12, 13], finish_reason=None)])
                emitted.set()
                await asyncio.Event().wait()

            async def abort(self, identity):
                aborted.append(identity)

        bridge = make_bridge(Engine())
        task = asyncio.create_task(bridge.dispatch({"method": "generate", "ids": [10, 11],
                                                   "remaining": 4, "expected_version": 2,
                                                   "migration_enabled": True}))
        await asyncio.wait_for(emitted.wait(), 2)
        status = await bridge.dispatch({"method": "status"})
        assert status["load"] == 1 and status["requests"][0]["generated_tokens"] == 2
        assert "task" not in status["requests"][0]
        with pytest.raises(RuntimeError, match="closed central generation admission"):
            await bridge.dispatch({"method": "migrate"})
        await bridge.dispatch({"method": "state", "state": "draining_shared"})
        assert (await bridge.dispatch({"method": "migrate"}))["requested"] == 1
        result = await asyncio.wait_for(task, 2)
        assert result == {"tokens": [12, 13], "finished": False, "version": 2, "rank": 1, "migrated": True}
        assert len(aborted) == 1 and not bridge.streams and bridge.requests == 0
        reply = await bridge.dispatch({"method": "generate", "ids": [10], "remaining": 4})
        assert reply["tokens"] == [] and not reply["finished"]
        await bridge.dispatch({"method": "state", "state": "resident"})
        assert not bridge.migration_requested

    asyncio.run(run())


def test_stale_policy_version_is_rejected_before_admission():
    async def run():
        bridge = make_bridge()
        with pytest.raises(RuntimeError, match="before admission"):
            await bridge.dispatch({"method": "generate", "expected_version": 1})
        assert bridge.requests == 0 and not bridge.streams

    asyncio.run(run())


def test_resume_uses_remaining_token_budget():
    async def run():
        bridge = make_bridge()

        async def generate(**kwargs):
            assert kwargs["sampling_params"].max_tokens == 3
            assert kwargs["sampling_params"].min_tokens == 3
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[12], finish_reason="stop")])]

        bridge.worker.generate = generate
        result = await bridge.dispatch({"method": "generate", "ids": [10, 11],
                                        "remaining": 3, "expected_version": 2})
        assert result["version"] == 2 and result["finished"]
        assert bridge.requests == 0

    asyncio.run(run())
