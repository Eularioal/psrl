"""Reject vocabulary holes and mask padded output rows before ordinary or migrated generation."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from science_env_bridge import NativeEngineBridge, TokenVocabulary  # noqa: E402


def test_sparse_vocabulary_preserves_special_tokens_and_existing_restrictions():
    vocabulary = TokenVocabulary(SimpleNamespace(get_vocab=lambda: {"a": 0, "eos": 3}))
    params = vocabulary.constrain(SimpleNamespace(allowed_token_ids=None))
    assert params.allowed_token_ids == [0, 3]
    vocabulary.validate([3], "output")
    with pytest.raises(ValueError, match="Invalid input token 1"):
        vocabulary.validate([1], "input")
    restricted = vocabulary.constrain(SimpleNamespace(allowed_token_ids=[3]))
    assert restricted.allowed_token_ids == [3]
    with pytest.raises(ValueError, match="Invalid allowed token"):
        vocabulary.constrain(SimpleNamespace(allowed_token_ids=[4]))


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("invalid_phase", [None, "input", "output"])
def test_generation_contract_covers_both_paths_and_keeps_failure_evidence(tmp_path, streaming, invalid_phase):
    async def scenario():
        calls = []
        worker = SimpleNamespace(
            _rank=0, _tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0, "eos": 2}),
            _sampling_params=SimpleNamespace(allowed_token_ids=None, max_tokens=8, min_tokens=0),
            _cfg=SimpleNamespace(science=SimpleNamespace(output=str(tmp_path)),
                                 runner=SimpleNamespace(seq_length=32)),
        )
        bridge = NativeEngineBridge(worker)
        bridge.ready = True
        bridge.version = 1
        output = [3] if invalid_phase == "output" else [2]

        async def generate(**kwargs):
            calls.append(kwargs)
            assert kwargs["sampling_params"].allowed_token_ids == [0, 2]
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=output, finish_reason="stop")])]

        async def stream(request, params, version):
            calls.append(request)
            assert params.allowed_token_ids == [0, 2]
            return dict(tokens=output, finished=True, version=version)

        worker.generate, bridge.generate_stream = generate, stream
        request = dict(method="generate", ids=[3] if invalid_phase == "input" else [0],
                       remaining=8, expected_version=1, migration_enabled=streaming)
        if invalid_phase:
            with pytest.raises(ValueError, match=f"Invalid {invalid_phase} token"):
                await bridge.dispatch(request)
            evidence = json.loads((tmp_path / "invalid-tokens-rank-0.jsonl").read_text())
            assert evidence["phase"] == invalid_phase
            assert evidence["request"] == request
            assert len(calls) == (0 if invalid_phase == "input" else 1)
        else:
            assert (await bridge.dispatch(request))["tokens"] == [2]
        assert bridge.requests == 0
        assert worker._sampling_params.allowed_token_ids is None

    asyncio.run(scenario())
