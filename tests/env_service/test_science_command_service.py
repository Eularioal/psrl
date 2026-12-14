"""Exercise the real-training adapter's checkpoint and ownership contract on CPU."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
for name in ("compare_science_environment_pool", "science_command_service"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
ScienceCommandService = sys.modules["science_command_service"].ScienceCommandService


@pytest.mark.asyncio
async def test_real_training_adapter_restores_only_its_matching_checkpoint(tmp_path):
    task = {"id": "a" * 32, "benchmark": "imageClassificationCifar10", "epochs": 32, "learning_rate": 0.001}
    folder = tmp_path / "episodes" / task["id"]
    (folder / "artifact").mkdir(parents=True)
    service = ScienceCommandService(
        {"output": str(tmp_path), "python": "python", "protocol_digest": "frozen", "gpu_wait_timeout_s": 10,
         "benchmarks": [task["benchmark"]]}
    )
    service._setup = AsyncMock()
    service.pool = SimpleNamespace(snapshot=lambda: {"idle": 1})
    environment = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(return_code=0)),
        _gpu_container_id=AsyncMock(return_value="container-a"),
        last_gpu_command={"capacity_released": True, "reservation_mode": "command", "gpu_indices": [5], "unit_id": "gpu-5"},
    )
    calls = []

    async def execute(argv, **kwargs):
        calls.append(argv)
        if "--mode train" in argv:
            (folder / "artifact/model.pt").write_bytes(b"checkpoint")
        return SimpleNamespace(
            return_code=0, stdout="PARTITION_RESULT=" + json.dumps({"cuda": 1, "cuda_readback": 528}), stderr=""
        )

    environment.exec_gpu = execute
    owner = SimpleNamespace(environment=environment, handle=SimpleNamespace(lease=SimpleNamespace(unit_id="gpu-4")))

    async def run(key, operation, **kwargs):
        assert key == task["id"]
        return await operation(owner)

    service.executor = SimpleNamespace(run=run)
    trained = await service.run(task, "train")
    assert trained["admission"]["unit_id"] == "gpu-5"
    environment._gpu_container_id = AsyncMock(return_value="container-b")
    verified = await service.run(task, "verify")
    assert verified["container"] == "container-b"
    assert f"/artifact/{task['id']}/artifact/model.pt" in calls[1]
    (folder / "artifact/model.pt").write_bytes(b"wrong-state")
    with pytest.raises(RuntimeError, match="identity"):
        await service.run(task, "verify")
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_real_training_adapter_rejects_unstructured_commands(tmp_path):
    service = ScienceCommandService({"output": str(tmp_path)})
    with pytest.raises(ValueError):
        await service.run({"id": "../outside"}, "shell")
