"""Regress deletion races that previously masked the original training exception."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

path = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts/native_owned_cleanup.py"
spec = importlib.util.spec_from_file_location("native_owned_cleanup_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_concurrent_removal_is_verified_instead_of_hiding_training_error(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "rm":
            return SimpleNamespace(returncode=1, stderr="No such container: owned", stdout="")
        return SimpleNamespace(returncode=0, stderr="", stdout="owned\n" if len(calls) == 1 else "")

    monkeypatch.setattr(module.subprocess, "run", run)
    result = module.cleanup_owned("this-study")
    assert result["complete"]
    assert result["attempts"][0]["exit_code"] == 1
    assert all("this-study" in call[-1] for call in calls if call[1] == "ps")


def fake_clock(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    return clock


def test_persistent_owned_container_fails_closed(monkeypatch):
    fake_clock(monkeypatch)
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(returncode=1, stderr="removal busy", stdout="owned\n"))
    result = module.cleanup_owned("this-study")
    assert not result["complete"]
    assert len(result["attempts"]) == 3


def test_post_ray_signal_restore_runs_finally_in_a_real_process(tmp_path):
    code = '''
import os, signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from native_owned_cleanup import restore_cleanup_signal
signal.signal(signal.SIGTERM, lambda *args: os._exit(15))
if sys.argv[3] == "restore":
    restore_cleanup_signal()
try:
    print("ready", flush=True)
    time.sleep(30)
finally:
    Path(sys.argv[2]).write_text("cleanup executed")
'''
    for mode in ("original_handler", "restore"):
        marker = tmp_path / mode
        process = subprocess.Popen(
            [sys.executable, "-c", code, str(path.parent), str(marker), mode],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        try:
            assert process.stdout.readline().strip() == "ready"
            process.terminate()
            process.wait(timeout=3)
            assert marker.exists() == (mode == "restore")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)


def test_slow_removal_completes_after_three_attempts(monkeypatch):
    clock = fake_clock(monkeypatch)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] <= 5
        if command[1] == "rm":
            return SimpleNamespace(returncode=1, stderr="removal already in progress", stdout="")
        return SimpleNamespace(returncode=0, stderr="", stdout="owned\n" if clock[0] < 2 else "")

    monkeypatch.setattr(module.subprocess, "run", run)
    result = module.cleanup_owned("this-study", timeout_s=5)
    assert result["complete"]
    assert len(result["attempts"]) == 3
    assert clock[0] == 2
