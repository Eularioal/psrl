"""Inspect nested experiment deadlines before copying or launching a workload."""

import ast
import math


def validate_deadlines(**limits):
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Deadline {name!r} must be a positive finite number, got {value!r}.")


def command_deadline(source):
    """Read the actual exec_gpu execution limit without importing the agent."""
    values = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "exec_gpu":
            options = [kw.value for kw in node.keywords if kw.arg == "timeout_sec"]
            if len(options) != 1 or not isinstance(options[0], ast.Constant):
                raise ValueError("The frozen GPU command deadline must be an explicit numeric constant.")
            value = options[0].value
            validate_deadlines(command_s=value)
            values.append(value)
    if not values or len(set(values)) != 1:
        raise ValueError("The frozen workload must have one unambiguous GPU command deadline.")
    return values[0]


def budget_report(*, arm_s, episode_s, gpu_wait_s, command_s, agent_source, groups, steps):
    validate_deadlines(arm_s=arm_s, episode_s=episode_s, gpu_wait_s=gpu_wait_s, command_s=command_s)
    actual = command_deadline(agent_source)
    if actual != command_s:
        raise ValueError(f"Reported command deadline {command_s!r} differs from executable limit {actual!r}.")
    for name, count in (("groups", groups), ("steps", steps)):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"Workload count {name!r} must be a positive integer.")
    warnings = []
    if gpu_wait_s >= episode_s:
        warnings.append("A single resource wait can consume the full episode deadline before execution starts.")
    residual = episode_s - gpu_wait_s - 2 * command_s
    if residual <= 0:
        warnings.append(
            "One maximum resource wait plus two maximum commands leaves no episode budget for other work. "
            "This is a configured-limit scenario, not a predicted duration or proof of infeasibility."
        )
    if episode_s >= arm_s:
        warnings.append("The arm deadline can end an episode early and also covers initialization and all steps.")
    return {
        "schema": 1,
        "limits_s": dict(arm=arm_s, episode=episode_s, resource_wait=gpu_wait_s, command=command_s),
        "command_limit_verified_against_source": True,
        "scenario": {
            "resource_waits": 1,
            "sequential_commands": 2,
            "remaining_after_configured_limits_s": residual,
            "meaning": "Illustration only. Command mode can wait again before later commands.",
            "excluded_work": ["model_requests", "container_start", "additional_waits", "cleanup"],
        },
        "workload": {
            "steps": steps, "groups_per_step": groups, "rollouts_per_group": 2,
            "trajectories_per_step": groups * 2, "total_trajectories": steps * groups * 2,
            "total_gpu_commands": steps * groups * 4,
            "peak_concurrent_requests": None,
            "concurrency_note": "Cumulative workload is not concurrency. Prefetch and workers determine the peak.",
        },
        "warnings": warnings,
        "policy": "Report risks without changing any arm's limits or predicting queue completion.",
    }
