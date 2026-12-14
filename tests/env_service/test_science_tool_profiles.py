"""Check method-specific switches independently of Docker and GPU hardware."""

import argparse
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts")
)
import science_import_parent as parent  # noqa: E402
from science_tool_profiles import PROFILES, add_tool_arguments  # noqa: E402


def test_default_keeps_historical_budget():
    parser = argparse.ArgumentParser()
    add_tool_arguments(parser)
    args = parser.parse_args([])
    assert args.tool_profile == "classic" and not args.env_preload_bert
    settings = PROFILES[args.tool_profile].settings("env_full")
    assert (settings["pool_slots"], settings["slots_per_gpu"]) == (8, 1)
    assert settings["cpu_import_parent"] is False
    with pytest.raises(ValueError, match="parent"):
        PROFILES["classic"].settings("env_full", bert=True)


@pytest.mark.parametrize(
    "method,policy",
    [
        ("env_full", "least_pressure"),
        ("episode_static", "first_fit"),
        ("command_static", "first_fit"),
        ("rlinf_author", "fixed_rotation"),
        ("dynarl_author", "fixed_rotation"),
        ("rlinf_author_profile", "fixed_rotation"),
    ],
)
def test_capacity_budget_and_preloading_scope(method, policy):
    settings = PROFILES["capacity16"].settings(method, bert=True)
    assert (settings["pool_slots"], settings["slots_per_gpu"]) == (16, 0)
    assert settings["base_language_import"] and settings["cpu_import_parent"]
    assert (settings["bert_mode"] == "eager") == (method == "env_full")
    assert settings["command_placement_policy"] == policy
    assert PROFILES["capacity16"].settings(method)["bert_mode"] == "off"


def test_parent_masks_devices_before_loading_torch(monkeypatch):
    monkeypatch.setattr(parent.os, "getpid", lambda: 2)
    monkeypatch.setattr(parent.os, "umask", lambda mask: 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-visible")
    monkeypatch.setenv("PYTORCH_NVML_BASED_CUDA_CHECK", "0")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    with pytest.raises(RuntimeError, match="PID 1"):
        parent.serve(True)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] == "1"


def test_command_requires_a_single_uuid_and_private_verification():
    gpu = "GPU-aaaaaaaa-0123-4567-89ab-0123456789ab"
    args = [
        "--mode",
        "verify",
        "--steps",
        "32",
        "--learning-rate",
        "0.001",
        "--data-root",
        "/benchmark/naturalLanguageInferenceMNLI/private",
        "--checkpoint",
        "/artifact/" + "a" * 32 + "/artifact/model.pt",
    ]
    parent.validate(args, gpu)
    with pytest.raises(ValueError, match="UUID"):
        parent.validate(args, gpu + "," + gpu)
    args[7] = args[7].replace("private", "public")
    with pytest.raises(ValueError, match="path"):
        parent.validate(args, gpu)


def test_local_code_only_for_full_env():
    for name in ("env_full", "episode_static", "command_static", "rlinf_author", "dynarl_author"):
        assert PROFILES["capacity16"].settings(name, local_tf=True)["local_tf"] == (name == "env_full")
    with pytest.raises(ValueError, match="CPU parent"):
        PROFILES["classic"].settings("env_full", local_tf=True)


def test_staging_rechecks_bytes_and_excludes_bytecode(tmp_path, monkeypatch):
    import base64
    import hashlib
    from types import SimpleNamespace

    import science_tf_local as local

    source = tmp_path / "source"
    name = "transformers/__init__.py"
    (source / "transformers").mkdir(parents=True)
    content = b"pass\n"
    (source / name).write_bytes(content)
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
    record = f"{name},sha256={digest},5\ntransformers/__pycache__/a.pyc,,\n"
    dist = SimpleNamespace(version="fixture", read_text=lambda _: record, locate_file=lambda f: source / f)
    monkeypatch.setattr(local.importlib.metadata, "distribution", lambda _: dist)
    root = tmp_path / "staged"
    assert local.stage(root)["files"] == 1
    assert (root / name).read_bytes() == content
    with pytest.raises(FileExistsError):
        local.stage(root)
    (source / name).write_bytes(b"oops\n")
    with pytest.raises(ValueError, match="RECORD"):
        local.stage(tmp_path / "next")
    record += "transformers/../escape,sha256=a,1\n"
    with pytest.raises(ValueError, match="escape"):
        local.stage(tmp_path / "other")


def test_partial_snapshot_rejected_before_preparation(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import prepare_author_gpu_comparison as prepare

    monkeypatch.setattr(prepare, "SCRIPTS", tmp_path)
    monkeypatch.setattr(prepare, "prepare_common", lambda args: pytest.fail("Started preparing incomplete source"))
    args = SimpleNamespace(stage="calibration", steps=2, workload="heterogeneous", tool_epochs=32)
    with pytest.raises(FileNotFoundError, match="science_import_parent"):
        prepare.main(args)


@pytest.mark.parametrize("mode", ["default", "late", "first_ready"])
def test_env_binding_never_changes_other_arms(mode):
    parser = argparse.ArgumentParser()
    add_tool_arguments(parser)
    assert parser.parse_args([]).env_binding == "default"
    selected = parser.parse_args(["--env-binding", mode]).env_binding
    arms = ("env_full", "rlinf_author_profile", "rlinf_author", "dynarl_author", "command_static", "episode_static")
    for arm in arms:
        actual = PROFILES["capacity16"].settings(arm, env_binding=selected)
        assert actual["env_binding"] == (selected if arm == "env_full" else "default")
