"""Keep reward processing usable without importing inference deployment code."""

import os
import subprocess
import sys


def test_reward_import_and_score_without_inference_implementation():
    script = '''
import asyncio
import importlib.abc
import sys
from types import SimpleNamespace

class BlockInference(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "psrl.workers.gen.vllm_async_server":
            raise AssertionError("Reward processing imported inference deployment.")

sys.meta_path.insert(0, BlockInference())
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from psrl.workers.reward.reward_manager import RewardLoopManager
from psrl.workers.reward.reward_loop import get_reward_manager_cls

async def verify():
    for name in ("naive", "dapo", "gdpo", "gen", "prime"):
        assert get_reward_manager_cls(name) is not None
    def score(**kwargs):
        assert kwargs["solution_str"] == "answer"
        assert kwargs["ground_truth"] == "answer"
        return {"score": 0.75, "source": "cpu-contract"}
    manager = get_reward_manager_cls("naive")(
        OmegaConf.create({}), SimpleNamespace(decode=lambda *a, **k: "answer"), score
    )
    data = TensorDict({
        "responses": torch.tensor([[1, 2, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
        "data_source": ["contract"],
        "reward_model": [{"ground_truth": "answer"}],
    }, batch_size=[1])
    result = await manager.run_single(data)
    assert result["reward_score"] == 0.75
    assert result["reward_extra_info"]["source"] == "cpu-contract"
    parser = get_reward_manager_cls("gen").__new__(get_reward_manager_cls("gen"))
    parsed = parser._parse_classify_response({"data": [{"embedding": [0.25]}]}, "request")
    assert parsed["rm_output_value"] == 0.25
    assert "psrl.workers.gen.vllm_async_server" not in sys.modules
    assert "vllm" not in sys.modules

asyncio.run(verify())
'''
    subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1"),
        check=True,
        timeout=180,
    )
