"""Exercise the feedback rule without importing the training runtime."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"))
from replay_science_sharing import replay  # noqa: E402


def observation(wait, remote):
    return {"window": 10, "backlog": wait, "remote": remote}


def test_credit_preserves_demand_and_exits_after_a_quiet_step():
    pair = {
        "command": [observation(20, 0)] * 4,
        "env": [observation(0, 0), observation(0, 20), observation(0, 0), observation(0, 0)],
    }
    assert replay(pair, credit=0)["share_steps"] == [2, 4]
    assert replay(pair)["share_steps"] == [2, 3]
    assert replay(pair, credit=0.5)["switches"] == 2


def test_no_lookahead_or_unused_arm_feedback():
    pair = {"command": [observation(1, 0), observation(30, 0)], "env": [observation(100, 0)] * 2}
    assert replay(pair)["share_steps"] == []
    pair["env"].pop()
    with pytest.raises(ValueError, match="equal length"):
        replay(pair)


def test_zero_window_fails_closed():
    bad = [{"window": 0, "backlog": 0, "remote": 0}]
    with pytest.raises(ValueError, match="interval"):
        replay({"command": bad, "env": bad})
