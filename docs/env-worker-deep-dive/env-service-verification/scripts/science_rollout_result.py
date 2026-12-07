"""Convert completed Science trajectories to native RLinf training data."""

import torch
from rlinf.data.schema.reasoning_results import RolloutResult


def make_rollout_result(states):
    if not states or not all(state.complete and len(state.tools) == 2 for state in states):
        raise RuntimeError("Science group was published before all tools completed.")
    return RolloutResult(
        num_sequence=len(states), group_size=len(states),
        prompt_lengths=[len(s.prompt) for s in states], prompt_ids=[s.prompt for s in states],
        response_lengths=[len(s.tokens) for s in states], response_ids=[s.tokens for s in states],
        response_mask=[s.mask for s in states], is_end=[True] * len(states),
        rewards=torch.tensor([float(s.tools[-1]["result"]["reward"]) for s in states], dtype=torch.float32),
    )
