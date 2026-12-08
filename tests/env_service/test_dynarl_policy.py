"""Exercise the DynaRL candidate search and common partition controller."""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from psrl.workers.gen.dynarl_policy import DynaRLSample

from tests.env_service.test_live_partition import CONFIG, Coordinator, Remote, module


@pytest.fixture
def profile_path(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "initial_environment_gpus": 3,
                "model_requests_per_trajectory": 3,
                "gpu_commands_per_trajectory": 2,
                "model_requests_per_s": [3, 9, 12],
                "environment_commands_per_s": [2, 5, 8],
            }
        )
    )
    return path


def make_policy(path, **updates):
    config = dict(
        CONFIG,
        decision_policy="dynarl_algorithm1",
        dynarl_profile=path,
        dynarl_low_utilization=0.2,
        dynarl_low_worker_fraction=0.8,
    )
    return module.make_partition_policy({**config, **updates})


def sample(kv=(0.1, 0.1, 0.1), **fields):
    defaults = dict(model_completed=None, environment_returned=None, model_queued=False, environment_queued=False)
    return DynaRLSample(kv_usage=kv, **(defaults | fields))


def test_donor_detection_and_best_candidate_do_not_reduce_to_request_count(profile_path):
    policy = make_policy(profile_path)
    policy.validate_pool(3, 3)
    # Both candidates fit the request count. The paper objective prefers keeping two replicas.
    for now in (0, 2, 4):
        assert policy.observe(now, 3, 0, 8, 0, True, sample=sample()) is None
    assert policy.observe(6, 3, 0, 8, 0, True, sample=sample()) == "borrow"
    assert policy.estimate["target_inference_replicas"] == 2
    assert [row["bottleneck_trajectories_per_s"] for row in policy.estimate["candidates"]] == [1.0, 2.5, 1.0]


def test_equal_predicted_bottleneck_keeps_current_allocation(profile_path):
    profile = json.loads(profile_path.read_text())
    profile["fixed_training_trajectories_per_s"] = 1
    profile_path.write_text(json.dumps(profile))
    policy = make_policy(profile_path)
    for now in (0, 2, 4, 6):
        assert policy.observe(now, 3, 0, 8, 0, True, sample=sample()) is None
    assert policy.estimate["target_inference_replicas"] == 3


def test_window_is_time_weighted_and_requires_strict_worker_fraction(profile_path):
    policy = make_policy(profile_path, dynarl_low_worker_fraction=2 / 3)
    policy.observe(0, 3, 0, 0, 0, False, sample=sample((0.8, 0.0, 0.0)))
    policy.observe(4, 3, 0, 0, 0, False, sample=sample((0.0, 0.0, 0.0)))
    assert policy.observe(6, 3, 0, 0, 0, True, sample=sample((0.0, 0.0, 0.0))) is None
    assert policy.estimate["kv_window_averages"] == pytest.approx((0.8 * 4 / 6, 0, 0))
    assert policy.observe(10, 3, 0, 0, 0, True, sample=sample((0.0, 0.0, 0.0))) == "borrow"


def test_missing_observation_and_poll_gaps_invalidate_donor_window(profile_path):
    policy = make_policy(profile_path)
    for now in (0, 2, 4):
        policy.observe(now, 3, 0, 0, 0, False, sample=sample())
    assert policy.observe(6, 3, 0, 4, 0, True, sample=sample((None, 0.0, 0.0))) is None
    assert policy.estimate["reason"] == "kv_sample_unavailable"
    for now in (8, 10, 12, 20, 22, 24):
        assert policy.observe(now, 3, 0, 0, 0, True, sample=sample()) is None
    assert policy.observe(26, 3, 0, 0, 0, True, sample=sample()) == "borrow"


def test_online_fit_uses_queued_completions_and_resets_windows_on_transfer(profile_path):
    policy = make_policy(profile_path)
    for now in (0, 2, 4, 6):
        policy.observe(
            now,
            3,
            0,
            0,
            0,
            False,
            sample=sample(environment_queued=True, environment_returned=now),
        )
    # The prior is two commands per second. Observing one under queueing lowers the fit.
    assert 1 < policy.environment.predict(3) < 2
    old_rate = policy.environment.predict(3)
    policy.changed()
    for now in (8, 10, 12, 14):
        policy.observe(
            now,
            2,
            1,
            0,
            0,
            False,
            sample=sample((0.1, 0.1), environment_returned=2 * now),
        )
    assert policy.environment.predict(3) == old_rate


def test_recall_precedes_kv_donor_detection(profile_path):
    policy = make_policy(profile_path)
    invalid = sample((None, None), model_queued=True)
    for now in (0, 2):
        assert policy.observe(now, 2, 1, 32, 1, True, sample=invalid) is None
    assert policy.observe(4, 2, 1, 32, 1, True, sample=invalid) == "restore"


def test_profile_must_cover_real_topology(profile_path):
    policy = make_policy(profile_path)
    with pytest.raises(ValueError, match="dedicated GPU"):
        policy.validate_pool(3, 4)
    with pytest.raises(ValueError, match="reachable allocations"):
        policy.validate_pool(4, 3)


@pytest.mark.asyncio
async def test_controller_uses_kv_and_the_same_gpu_transition(profile_path, monkeypatch):
    c = Coordinator()
    c._env_partition_policy = make_policy(profile_path, dynarl_low_worker_fraction=0.5)
    c._env_partition_config = c._env_partition_policy.config
    c._env_partition_states = dict.fromkeys(("a", "b", "c"), "resident")
    c.instance_to_model_version = {(replica, 0): 4 for replica in "abc"}
    c.replica_sync_tasks = {}
    c._gateway_get_json = AsyncMock(return_value={"pending_request_num": 0})
    c.router.partition_snapshot = AsyncMock(
        return_value={"unit": {"waiting": 2, "shared_active": 0, "returned_commands": 0}}
    )
    c.server_handles = {
        replica: Remote(SimpleNamespace(env_partition_load=AsyncMock(return_value=1))) for replica in "abc"
    }
    c.instance_to_engine_status = {
        (replica, 0): SimpleNamespace(
            model_version=4,
            snapshot={
                "sampled_at": time.time(),
                "has_scheduler_stats": True,
                "scheduler_stats": {"kv_cache_usage": 0.9 if replica == "a" else 0.1},
                "finished_requests_total": 0,
            },
        )
        for replica in "abc"
    }
    c._partition_transition = AsyncMock()
    t = 0
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: t, time=time.time))
    for t in (0, 2, 4, 6):
        await c._env_partition_tick()
    c._partition_transition.assert_awaited_once_with("b", "borrow")
    assert c.env_partition_status()["profile_sha256"] == c._env_partition_policy.profile_sha256
    assert c._env_partition_events[-1]["capacity_estimate"]["target_inference_replicas"] == 2
