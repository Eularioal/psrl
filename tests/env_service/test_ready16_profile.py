"""Ensure calibration and Science comparisons preserve the declared policy boundaries."""

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"))
from author_common_backend import validate_ready_policy  # noqa: E402
from science_tool_profiles import PROFILES, add_tool_arguments  # noqa: E402


@pytest.mark.parametrize("name", ["rlinf_author_profile", "rlinf_author", "dynarl_author", "episode_static", "command_static", "env_full"])
def test_ready16_shared_import_and_binding(name):
    parser = argparse.ArgumentParser()
    add_tool_arguments(parser)
    args = parser.parse_args(["--tool-profile", "ready16"])
    profile = PROFILES[args.tool_profile]
    tools = profile.settings(name, env_binding=args.env_binding)
    assert tools["bert_mode"] == "eager" and tools["cpu_import_parent"]
    assert (tools["pool_slots"], tools["slots_per_gpu"]) == (16, 0)
    assert tools["command_placement_policy"] == ("least_pressure" if name == "env_full" else "first_fit")
    assert tools["env_binding"] == ("first_ready" if name == "env_full" else "default")
    with pytest.raises(ValueError, match="binding"):
        profile.settings(name, env_binding="late")


@pytest.mark.parametrize("name", ["rlinf_author_profile", "rlinf_author", "dynarl_author"])
def test_ready16_detects_policy_leaks_and_missing_scheduler(name):
    dynamic = name == "dynarl_author"
    tools = dict(PROFILES["ready16"].settings(name), resource_policy=name, resource_backend=False,
                 elastic=False, pooled_episode=False, reservation="command", late_bind=False, cpu_prepare=False,
                 migration={"enabled": False}, warm_size=0, gpus=[4, 5, 6, 7])
    cluster = dict(auto_scheduler=dynamic, use_pre_process_policy=dynamic, use_wait_before_last_iter_policy=dynamic)
    science = dict(env_backend=False, resource_backend=False, paper_priority=False)
    cfg = dict(cluster=cluster, science=science)
    validate_ready_policy(name, cfg, tools)
    for key, value in dict(elastic=True, env_binding="first_ready", slots_per_gpu=1, late_bind=True,
                           command_placement_policy="least_pressure", resource_backend=True, bert_mode="off").items():
        with pytest.raises(ValueError, match=key):
            validate_ready_policy(name, cfg, {**tools, key: value})
    for key in cluster:
        with pytest.raises(ValueError, match=key):
            validate_ready_policy(name, dict(cfg, cluster={**cluster, key: not dynamic}), tools)
    with pytest.raises(ValueError, match="experimental"):
        validate_ready_policy(name, dict(cfg, science=dict(science, paper_priority=True)), tools)
