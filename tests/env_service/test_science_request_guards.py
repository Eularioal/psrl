"""Check native bridge cancellation, fault fencing, versions and context limits."""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from rollout_engine_adapter import MeasuredEngineBridge  # noqa: E402
from science_env_bridge import NativeEngineBridge, rpc, unix_server  # noqa: E402


def owner(tmp_path, cls=NativeEngineBridge, engine=None):
    worker = SimpleNamespace(
        _rank=0, _async_engine=engine,
        _tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0, "eos": 1}),
        _sampling_params=SimpleNamespace(allowed_token_ids=None, max_tokens=4, min_tokens=4),
        _cfg=SimpleNamespace(runner=SimpleNamespace(seq_length=10),
                             science=SimpleNamespace(output=str(tmp_path))),
    )
    bridge = cls(worker)
    bridge.ready = bridge._gpu_weights_valid = True
    bridge.version = 1
    return bridge


def request(**fields):
    return dict(method="generate", ids=[0], remaining=4, expected_version=1, completed_tools=0, **fields)


def test_disconnect_cancels_the_entire_rpc_chain(tmp_path):
    async def scenario():
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def inner_dispatch(payload):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        inner = await unix_server(tmp_path / "inner", inner_dispatch)

        async def outer_dispatch(payload):
            return await rpc(tmp_path / "inner", "generate")

        outer = await unix_server(tmp_path / "outer", outer_dispatch)
        try:
            caller = asyncio.create_task(rpc(tmp_path / "outer", "generate", timeout=.05))
            await asyncio.wait_for(entered.wait(), 2)
            with pytest.raises(TimeoutError):
                await caller
            await asyncio.wait_for(cancelled.wait(), 2)
        finally:
            outer.close()
            inner.close()
            await outer.wait_closed()
            await inner.wait_closed()
            await asyncio.sleep(.02)

    asyncio.run(scenario())


def test_control_transition_finishes_after_caller_disconnects(tmp_path):
    async def scenario():
        entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def dispatch(payload):
            entered.set()
            await release.wait()
            finished.set()
            return {"ok": True}

        server = await unix_server(tmp_path / "control", dispatch)
        try:
            caller = asyncio.create_task(rpc(tmp_path / "control", "sleep", timeout=.05))
            await entered.wait()
            with pytest.raises(TimeoutError):
                await caller
            assert not finished.is_set(), "The transition must still await its completion."
            release.set()
            await asyncio.wait_for(finished.wait(), 2)
            await asyncio.sleep(.02)
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(scenario())


@pytest.mark.parametrize("cls", [NativeEngineBridge, MeasuredEngineBridge])
def test_abort_failure_quarantines_both_streaming_bridges(tmp_path, monkeypatch, cls):
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(CUMULATIVE="cumulative")
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)

    async def scenario():
        class Engine:
            async def generate(self, **kwargs):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason="stop")])

            async def abort(self, identity):
                raise RuntimeError("Injected abort failure.")

        bridge = owner(tmp_path, cls, Engine())
        with pytest.raises(RuntimeError, match="Injected abort"):
            await bridge.dispatch(request(migration_enabled=True))
        assert not bridge.ready and not bridge._gpu_weights_valid, "An uncertain engine must close admission."
        assert bridge.requests == 0 and not bridge.streams, "Local tasks must be removed."
        assert len(bridge.unconfirmed_requests) == 1, "Remote uncertainty must remain recorded."
        assert bridge._gpu_control.partition_state == "quarantined", "GPU admission must stay closed."
        assert await bridge.acquire_env_command("new-command") is None, "No new command may share this engine."
        for method in ("status", "state", "sleep", "wake", "generate", "migrate"):
            with pytest.raises(RuntimeError, match="quarantined"):
                await bridge.dispatch(dict(method=method, state="resident"))
        evidence = json.loads((tmp_path / "generation-boundaries-rank-0.jsonl").read_text())
        assert evidence["event"] == "engine_quarantined", "The failure must have a durable record."

    asyncio.run(scenario())


def test_ordinary_generation_rejects_version_change_at_return(tmp_path):
    async def scenario():
        bridge = owner(tmp_path)

        async def generate(**kwargs):
            bridge.version = 2
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason="stop")])]

        bridge.worker.generate = generate
        with pytest.raises(RuntimeError, match="Weights changed"):
            await bridge.dispatch(request())
        assert not bridge.ready and bridge.failure, "Version uncertainty must fail closed."

    asyncio.run(scenario())


def test_ordinary_cancellation_keeps_uncertain_engine_closed(tmp_path):
    async def scenario():
        bridge = owner(tmp_path)
        entered = asyncio.Event()

        async def generate(**kwargs):
            entered.set()
            await asyncio.Event().wait()

        bridge.worker.generate = generate
        operation = asyncio.create_task(bridge.dispatch(request()))
        await entered.wait()
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
        assert bridge.requests == 0 and bridge.unconfirmed_requests, "Cancellation must retain its uncertainty."
        assert not bridge.ready, "An unconfirmed cancellation must close admission."

    asyncio.run(scenario())


def test_context_budget_clamps_before_engine_and_retains_evidence(tmp_path):
    async def scenario():
        bridge = owner(tmp_path)
        calls = []

        async def generate(**kwargs):
            calls.append(kwargs)
            params = kwargs["sampling_params"]
            assert params.max_tokens == params.min_tokens == 1, "The engine may use only the remaining context."
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason="length")])]

        bridge.worker.generate = generate
        payload = request()
        payload["ids"] = [0] * 9
        result = await bridge.dispatch(payload)
        assert result["finished"], "Context exhaustion must end this generation."
        evidence = json.loads((tmp_path / "generation-boundaries-rank-0.jsonl").read_text())
        assert evidence["requested_tokens"] == 4 and evidence["allowed_tokens"] == 1, "Clipping must be recorded."
        payload["ids"] = [0] * 10
        with pytest.raises(ValueError, match="context limit"):
            await bridge.dispatch(payload)
        assert len(calls) == 1, "A full context must be rejected before the engine."

    asyncio.run(scenario())


def test_native_weight_sync_failure_retains_fence(tmp_path, monkeypatch):
    native = ModuleType("rlinf.workers.rollout.vllm.vllm_worker")

    class Parent:
        async def sync_model_from_actor(self):
            raise RuntimeError("Injected weight transfer failure.")

    native.VLLMWorker = Parent
    monkeypatch.setitem(sys.modules, native.__name__, native)
    pool = ModuleType("rlinf_vision_pool")
    pool.run_tool = None
    monkeypatch.setitem(sys.modules, pool.__name__, pool)
    result = ModuleType("science_rollout_result")
    result.make_rollout_result = None
    monkeypatch.setitem(sys.modules, result.__name__, result)
    spec = importlib.util.spec_from_file_location("science_guard_worker", SCRIPTS / "rlinf_science_rollout.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def scenario():
        worker = module.ScienceVLLMWorker()
        bridge = owner(tmp_path)
        worker.science_bridge = bridge
        with pytest.raises(RuntimeError, match="weight transfer"):
            await worker.sync_model_from_actor()
        assert bridge.version == 1, "Failed transfer must not advance the version."
        assert not bridge._gpu_sync_active, "The in-progress flag must end on failure."
        assert not bridge.ready and not bridge._gpu_weights_valid, "Failed transfer must not reopen admission."

    asyncio.run(scenario())


@pytest.mark.parametrize("cls", [NativeEngineBridge, MeasuredEngineBridge])
def test_migration_does_not_wait_forever_for_cancelled_consumer(tmp_path, monkeypatch, cls):
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(CUMULATIVE="cumulative")
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)

    async def scenario():
        entered = asyncio.Event()

        class Engine:
            async def generate(self, **kwargs):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason=None)])
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    await asyncio.Event().wait()

            async def abort(self, identity):
                pass

        bridge = owner(tmp_path, cls, Engine())
        bridge.stream_cleanup_timeout_s = .02
        operation = asyncio.create_task(bridge.dispatch(request(migration_enabled=True)))
        await entered.wait()
        consumer = next(iter(bridge.streams.values()))["task"]
        await bridge.dispatch(dict(method="state", state="draining_shared"))
        await bridge.dispatch(dict(method="migrate"))
        with pytest.raises(TimeoutError, match="acknowledge"):
            await asyncio.wait_for(operation, 1)
        assert not bridge.ready and bridge.unconfirmed_requests, "Slow cancellation must keep admission closed."
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)

    asyncio.run(scenario())


def test_standalone_probe_supplies_the_real_bridge_contract(tmp_path, monkeypatch):
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(CUMULATIVE="cumulative")
    monkeypatch.setitem(sys.modules, sampling.__name__, sampling)
    vllm = ModuleType("vllm")
    vllm.AsyncEngineArgs = lambda **kwargs: SimpleNamespace(**kwargs)
    vllm.SamplingParams = lambda **kwargs: SimpleNamespace(allowed_token_ids=None, **kwargs)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    tokenizer = SimpleNamespace(get_vocab=lambda: {"a": 0, "eos": 1})
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    events = []

    class Engine:
        async def generate(self, **kwargs):
            assert kwargs["sampling_params"].allowed_token_ids == [0, 1], "Probe generation must use the token guard."
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason="stop")])

        async def abort(self, identity):
            events.append("aborted")

        def shutdown(self):
            events.append("shutdown")

    native = ModuleType("vllm.v1.engine.async_llm")
    native.AsyncLLM = SimpleNamespace(from_engine_args=lambda args: Engine())
    monkeypatch.setitem(sys.modules, native.__name__, native)
    spec = importlib.util.spec_from_file_location("science_guard_probe", SCRIPTS / "probe_science_migration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def scenario():
        callbacks = []
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", lambda signum, callback: callbacks.append(callback))

        async def server(path, dispatch):
            class Server:
                async def __aenter__(self):
                    response = await dispatch(request(migration_enabled=True))
                    assert response["tokens"] == [1], "The probe's first request must complete."
                    callbacks[0]()
                    return self

                async def __aexit__(self, *args):
                    pass

            return Server()

        monkeypatch.setattr(module, "unix_server", server)
        await module.engine(SimpleNamespace(model="local-model", engine=0, root=tmp_path))
        assert events == ["aborted", "shutdown"], "The probe must clean up the request and engine."

    asyncio.run(scenario())


@pytest.mark.parametrize("method", ["sleep", "wake"])
def test_model_control_failure_does_not_reopen_gpu_admission(tmp_path, method):
    async def scenario():
        class Engine:
            async def collective_rpc(self, name, **kwargs):
                raise RuntimeError("Injected model control failure.")

        bridge = owner(tmp_path, engine=Engine())
        with pytest.raises(RuntimeError, match="model control failure"):
            await bridge.dispatch(dict(method=method))
        assert bridge._gpu_control.partition_state == "quarantined", "Ambiguous model changes must retain the fence."
        assert not bridge.ready and not bridge._gpu_weights_valid, "No new generation or shared commands may start."

    asyncio.run(scenario())
