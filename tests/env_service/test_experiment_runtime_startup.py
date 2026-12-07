"""Keep a transient Docker probe timeout inside the bounded startup wait."""

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts/prepare_vision_fleet.py"
TEMPLATE = """def prepare():
    owner = {'pid':daemon.pid, 'identity': identity(daemon.pid)}
    for _ in range(30):
        if run(['docker','info'],timeout=5).returncode == 0:
            break
        assert daemon.poll() is None, 'Owned Docker daemon exited.'
        time.sleep(1)
    else:
        raise TimeoutError('Owned Docker daemon startup exceeded the budget.')
    return owner
"""


@pytest.mark.parametrize("failure", [None, "probe", "identity", "exit"])
def test_daemon_readiness_handles_timeout_and_stays_bounded(tmp_path, failure):
    functions = [node for node in ast.parse(SCRIPT.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in {"replace_once", "fix_runtime_startup"}]
    patcher = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SCRIPT), "exec"), patcher)
    runtime = tmp_path / "runtime.py"
    runtime.write_text(TEMPLATE)
    patcher["fix_runtime_startup"](runtime)
    now = [0.0]
    probes = []

    def sleep(duration):
        now[0] += duration

    def identity(pid):
        command = "" if now[0] == 0 or failure == "identity" else "dockerd\0--config-file\0owned.json\0"
        return dict(pid=pid, cmd=command)

    def run(command, timeout):
        probes.append(timeout)
        if len(probes) == 1 or failure == "probe":
            now[0] += timeout
            raise subprocess.TimeoutExpired(command, timeout)
        return SimpleNamespace(returncode=0)

    namespace = dict(
        daemon=SimpleNamespace(pid=123, poll=lambda: 1 if failure == "exit" else None),
        identity=identity, command=["dockerd", "--config-file", "owned.json"],
        time=SimpleNamespace(monotonic=lambda: now[0], sleep=sleep), subprocess=subprocess, run=run,
    )
    exec(compile(runtime.read_text(), str(runtime), "exec"), namespace)
    if failure:
        with pytest.raises(AssertionError if failure == "exit" else TimeoutError):
            namespace["prepare"]()
        assert now[0] <= (60.1 if failure == "probe" else 2.1), "Startup exceeded its bounded wait."
    else:
        owner = namespace["prepare"]()
        assert owner["identity"]["cmd"].startswith("dockerd\0"), "Ownership must use a settled command line."
        assert len(probes) == 2, "A single probe timeout must not abort daemon startup."
        assert 5 < now[0] < 7, "Successful readiness must stop further probing."
