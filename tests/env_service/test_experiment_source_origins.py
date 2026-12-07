"""Verify frozen import provenance without loading the GPU experiment driver."""

import ast
from pathlib import Path

import pytest


@pytest.fixture
def matches():
    script = Path(__file__).parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts/integrated_partition_training.py"
    function = next(node for node in ast.parse(script.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "module_origins_match")
    namespace = {"Path": Path}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), namespace)
    return namespace["module_origins_match"]


def test_frozen_root_alias_accepts_same_physical_module(tmp_path, matches):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    module = frozen / "module.py"
    module.touch()
    alias = tmp_path / "source"
    alias.symlink_to(frozen, target_is_directory=True)
    assert matches({"module": str(module)}, {"module": alias})
    assert matches({"module": str(alias / "module.py")}, {"module": frozen})


def test_module_symlink_cannot_escape_frozen_root(tmp_path, matches):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    outside = tmp_path / "external.py"
    outside.touch()
    (frozen / "module.py").symlink_to(outside)
    assert not matches({"module": str(frozen / "module.py")}, {"module": frozen})


@pytest.mark.parametrize("origin", [None, "absent.py"])
def test_missing_module_fails_closed(tmp_path, matches, origin):
    assert not matches({"module": origin}, {"module": tmp_path})


def test_preparer_updates_both_historical_import_checks(tmp_path):
    import sys

    scripts = Path(__file__).parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
    sys.path.insert(0, str(scripts))
    try:
        from prepare_vision_fleet import refresh_origin_validation
    finally:
        sys.path.pop(0)
    runner = tmp_path / "runner.py"
    runner.write_text('''from pathlib import Path
def gpu_layout():
    return 8
def driver_check(driver_imports, expected):
    return not any(not Path(driver_imports[name]).is_relative_to(root) for name, root in expected.items())
def worker_check(record, expected):
    return not any(not Path(record["worker_imports"][name]).is_relative_to(root) for name, root in expected.items())
''')
    refresh_origin_validation(runner, scripts / "integrated_partition_training.py")
    namespace = {}
    exec(compile(runner.read_text(), str(runner), "exec"), namespace)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    module = frozen / "module.py"
    module.touch()
    alias = tmp_path / "source"
    alias.symlink_to(frozen, target_is_directory=True)
    origins = {"module": str(module)}
    expected = {"module": alias}
    assert namespace["driver_check"](origins, expected)
    assert namespace["worker_check"]({"worker_imports": origins}, expected)
    assert namespace["gpu_layout"]() == 8


def test_two_hydra_runs_leave_shared_source_unchanged(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    scripts = Path(__file__).parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from experiment_source import manifest
    from prepare_vision_fleet import isolate_hydra_outputs

    frozen = tmp_path / "frozen"
    frozen.mkdir()
    app = frozen / "app.py"
    app.write_text('''import hydra
@hydra.main(version_base=None, config_path=None, config_name=None)
def main(config):
    print("Hydra initialized.")
if __name__ == "__main__":
    main()
''')
    runner = frozen / "runner.py"
    runner.write_text('''def overrides_for(arm):
    if True:
        overrides = [
        ]
        return overrides
''')
    isolate_hydra_outputs(runner)
    namespace = {}
    exec(compile(runner.read_text(), str(runner), "exec"), namespace)
    before = manifest(frozen)
    for name in ("complete", "static"):
        arm = tmp_path / name
        arm.mkdir()
        subprocess.run(
            [sys.executable, str(app), *namespace["overrides_for"](arm)],
            cwd=frozen, check=True, capture_output=True, text=True, timeout=120,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        assert (arm / "hydra/.hydra/config.yaml").is_file()
        assert manifest(frozen) == before
    assert not (frozen / "outputs").exists()
