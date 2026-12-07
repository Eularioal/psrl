"""Exercise the author data conversion on CPU before allocating GPUs."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("rlinf", reason="Provide the frozen RLinf author checkout on PYTHONPATH.")
SCRIPTS = (Path(__file__).resolve().parents[2]
           / "docs/env-worker-deep-dive/env-service-verification/scripts")
sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402
from rlinf.data.schema.reasoning_results import RolloutResult  # noqa: E402
from rlinf.scheduler import Worker  # noqa: E402
from science_multiturn_state import ScienceTrajectory  # noqa: E402
from science_rollout_result import make_rollout_result  # noqa: E402


def completed(task, reward):
    return ScienceTrajectory(
        {"id": task}, [10, 11], 4, stage=5, tokens=[20, 99, 21, 99, 22],
        mask=[1, 0, 1, 0, 1], tools=[{"result": {"updates": 4}}, {"result": {"reward": reward}}],
        requests=3,
    )


def test_native_actor_batch_preserves_reward_and_masks_after_merge(monkeypatch):
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    groups = [make_rollout_result([completed(f"{i}-a", .25), completed(f"{i}-b", .5)]) for i in range(2)]
    merged = RolloutResult.merge_result_list(groups)
    split = RolloutResult.split_results(merged, split_num=2)
    assert len(split) == 2
    for group in split:
        batch = group.to_actor_batch(data_seq_length=4, training_seq_length=12, pad_token=0)
        assert batch["input_ids"].shape == (2, 12)
        assert batch["rewards"].dtype == torch.float32
        assert batch["rewards"].tolist() == [.25, .5]
        assert batch["response_mask"][0].tolist() == [False] * 4 + [True, False, True, False, True] + [False] * 3
        assert batch["input_ids"][0, 4:9].tolist() == [20, 99, 21, 99, 22]


def test_native_actor_batch_reproduces_old_list_failure(monkeypatch):
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    group = make_rollout_result([completed("a", .25), completed("b", .5)])
    group.rewards = [.25, .5]
    with pytest.raises(AttributeError, match="numel"):
        group.to_actor_batch(data_seq_length=4, training_seq_length=12, pad_token=0)


def test_pending_tool_is_rejected_before_training():
    state = completed("a", .25)
    state.stage = 3
    with pytest.raises(RuntimeError, match="before all tools completed"):
        make_rollout_result([state])
