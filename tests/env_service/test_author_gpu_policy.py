"""Verify that backend translation preserves author placements and original sources."""

import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from author_gpu_policy import apply_static, verify_sources  # noqa: E402
from science_native_generation import generate_native  # noqa: E402


@pytest.mark.parametrize("model_control", [False, True])
def test_common_tool_backend_does_not_imply_env_model_controller(tmp_path, monkeypatch, model_control):
    import audit_science_common_backend as audit_module

    def write(path, value):
        path.write_text(json.dumps(value))

    arm = tmp_path / "arbitrary_author_name"
    arm.mkdir()
    (arm / "trajectories").mkdir()
    write(tmp_path / "protocol.json", {"scheduler_files": {}, "arms": [arm.name], "steps": 1,
                                      "expected": {"trajectories": 1}})
    write(arm / "config.yaml", {"science": {"env_backend": model_control, "formal_tools": True}})
    write(arm / "tools.json", {"reservation": "command"})
    write(arm / "status.json", {"started_at": 1, "finished_at": 5})
    write(arm / "trajectories/one.json", {"tools": [{"admission": {
        "requested_at": 2, "admitted_at": 3, "unit_id": "gpu-4", "reservation_mode": "command",
        "capacity_released": True}}]})
    write(arm / "pool-events.json", {"pool": [], "events": [{"event": "trajectory_finished", "task": "one"}]})
    write(arm / "env-control.json", {"error": None, "events": []})
    (arm / "driver.log").write_text("")
    monkeypatch.setattr(audit_module, "audit_arm", lambda path: {"status": "complete"})
    monkeypatch.setattr(audit_module, "audit_training", lambda *args: {"records": [{"at": 4}]})
    if model_control:
        with pytest.raises(ValueError, match="version barriers"):
            audit_module.audit(tmp_path)
    else:
        assert audit_module.audit(tmp_path)["status"] == "complete"


def test_temporal_author_plan_is_applied_to_real_runner_and_not_converted_to_equal_split():
    config = {"cluster": {"auto_scheduler": True}}
    apply_static(config, {"devices": 4, "mode": "collocated",
                         "placements": {"rollout": [0, 1, 2, 3], "inference": [0, 1, 2, 3],
                                        "actor": [0, 1, 2, 3]}})
    assert config["cluster"]["component_placement"] == {"actor,rollout": "0-3", "reward": "all"}
    assert config["cluster"]["auto_scheduler"] is False


def test_pipeline_author_plan_keeps_unequal_component_sizes():
    config = {"cluster": {}}
    apply_static(config, {"devices": 4, "mode": "disaggregated",
                         "placements": {"rollout": [0, 1], "inference": [2], "actor": [3]}})
    assert config["cluster"]["component_placement"] == {
        "rollout": "0-1", "inference": "2-2", "actor": "3-3", "reward": "all"}


def test_overlapping_pipeline_is_refused_before_execution():
    with pytest.raises(ValueError, match="disjoint"):
        apply_static({"cluster": {}}, {"devices": 4, "mode": "disaggregated",
                                     "placements": {"actor": [0, 1], "rollout": [1, 2]}})


def test_source_receipt_is_checked_against_archive_not_only_local_manifest(tmp_path):
    author = tmp_path / "author"
    file = author / "rlinf/scheduler/dynamic_scheduler/manager.py"
    file.parent.mkdir(parents=True)
    data = b"ORIGINAL = True\n"
    file.write_bytes(data)
    archive = tmp_path / "author.tar"
    with tarfile.open(archive, "w") as stream:
        item = tarfile.TarInfo(str(file.relative_to(author)))
        item.size = len(data)
        stream.addfile(item, io.BytesIO(data))
    assert verify_sources(author, archive)
    file.write_text("ORIGINAL = False\n")
    with pytest.raises(ValueError, match="pinned archive"):
        verify_sources(author, archive)


def worker(tokens=(1,), *, change_version=False):
    obj = SimpleNamespace(
        _tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 1, "b": 3}),
        _sampling_params=SimpleNamespace(allowed_token_ids=None, max_tokens=8, min_tokens=7),
        _cfg=SimpleNamespace(runner=SimpleNamespace(seq_length=4)), science_native_version=2,
    )

    async def generate(**kwargs):
        obj.received = kwargs
        if change_version:
            obj.science_native_version += 1
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens, finish_reason="stop")])]

    obj.generate = generate
    return obj


@pytest.mark.asyncio
async def test_native_policy_keeps_vocabulary_holes_and_accumulated_context_protection():
    obj = worker()
    assert await generate_native(obj, [1, 3, 1], 8) == ([1], True)
    params = obj.received["sampling_params"]
    assert params.allowed_token_ids == [1, 3]
    assert params.max_tokens == params.min_tokens == 1
    assert obj._sampling_params.max_tokens == 8


@pytest.mark.asyncio
async def test_native_policy_rejects_invalid_output_and_changed_weights():
    with pytest.raises(ValueError, match="Invalid output"):
        await generate_native(worker(tokens=(2,)), [1], 1)
    with pytest.raises(RuntimeError, match="weight version"):
        await generate_native(worker(change_version=True), [1], 1)


@pytest.mark.asyncio
async def test_native_policy_preserves_abort_continuation():
    obj = worker()

    async def interrupted(**kwargs):
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason="abort")])]

    obj.generate = interrupted
    assert await generate_native(obj, [3], 2) == ([1], False)


@pytest.mark.parametrize("method", ["run_training", "run_inference", "rollout"])
def test_cost_probe_uses_full_task_configuration_for_each_author_worker(tmp_path, method):
    from author_cost_probe import record
    from omegaconf import OmegaConf

    config = OmegaConf.create({"actor": {"model": {}},
                               "science": {"author_profile": True, "output": str(tmp_path)}})
    OmegaConf.set_struct(config, True)
    obj = SimpleNamespace(cfg=config, _cfg=config.actor if method != "rollout" else config,
                          _rank=0, _timer_metrics={method: 3.0})
    if method != "rollout":
        with pytest.raises(AttributeError):
            _ = obj._cfg.science
    record(obj, method, {method: 1.0}, 10.0)
    import json
    result = json.loads((tmp_path / "author-costs" / f"{method}-0.jsonl").read_text())
    assert result["author_timer_delta_s"][method] == 2.0
