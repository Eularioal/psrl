"""Give the independent RLinf arm the same trajectory container lifecycle."""

import asyncio
import json
import subprocess
import sys
import time
from functools import cache
from pathlib import Path

import pynvml
import yaml
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import EnvironmentConfig, NetworkPolicy
from harbor.models.trial.paths import TrialPaths


@cache
def hardware():
    pynvml.nvmlInit()
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
        devices = {}
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            uid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uid, bytes):
                uid = uid.decode()
            devices[index] = dict(index=index, minor=pynvml.nvmlDeviceGetMinorNumber(handle), uuid=uid, driver=driver)
        return devices
    finally:
        pynvml.nvmlShutdown()


def create_environment(settings, folder, artifact):
    """Use Harbor directly while RLinf owns placement and command admission."""
    devices = [hardware()[index] for index in settings["native_gpu_indices"]]
    mounts = [
        f"{settings['source']}:/study:ro",
        f"{settings['data']}:/benchmark:ro",
        f"{artifact}:/artifact:rw",
        f"{settings['bootstrap']}:/bootstrap:ro",
    ]
    for prefix in dict.fromkeys((Path(sys.executable).parent.parent, Path(sys.executable).resolve().parent.parent)):
        mounts.append(f"{prefix}:{prefix}:ro")
    for library, targets in (
        ("libcuda", ("libcuda.so.1", "libcuda.so")),
        ("libnvidia-ml", ("libnvidia-ml.so.1",)),
        ("libnvidia-ptxjitcompiler", ("libnvidia-ptxjitcompiler.so.1",)),
    ):
        filename = f"{library}.so.{devices[0]['driver']}"
        candidates = [Path(base) / filename for base in ("/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib")]
        host = next((candidate for candidate in candidates if candidate.is_file()), None)
        if host is None:
            raise FileNotFoundError(f"Missing driver library {filename!r}.")
        mounts.extend(f"{host}:/usr/lib64/{target}:ro" for target in targets)
    nodes = [f"/dev/nvidia{device['minor']}" for device in devices]
    nodes.extend(
        path for path in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools") if Path(path).exists()
    )
    (folder / "docker-compose.yaml").write_text(
        yaml.safe_dump(
            {
                "services": {
                    "main": {
                        "volumes": mounts,
                        "devices": [f"{path}:{path}" for path in nodes],
                        "labels": {"external.rlinf.study": settings["tag"], "external.rlinf.task": folder.name},
                        "environment": {
                            "PATH": f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
                            "PYTHONPATH": "/bootstrap",
                            "OMP_NUM_THREADS": "2",
                            "MKL_NUM_THREADS": "2",
                            "OPENBLAS_NUM_THREADS": "1",
                            "HF_HUB_OFFLINE": "1",
                            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                            "CUDA_VISIBLE_DEVICES": "",
                            "LD_LIBRARY_PATH": "/usr/lib64:/usr/local/cuda/lib64",
                        },
                    }
                }
            }
        )
    )
    return DockerEnvironment(
        environment_dir=folder,
        environment_name=f"{settings['tag']}-{folder.name[:10]}",
        session_id=folder.name,
        trial_paths=TrialPaths(folder / "trial"),
        task_env_config=EnvironmentConfig(
            docker_image=settings["image"], cpus=2, memory_mb=settings["container_memory_mb"]
        ),
        network_policy=NetworkPolicy(network_mode="no-network"),
    )


async def identify_container(settings, folder):
    result = await asyncio.to_thread(
        subprocess.run,
        [
            "docker",
            "ps",
            "-q",
            "--no-trunc",
            "--filter",
            f"label=external.rlinf.study={settings['tag']}",
            "--filter",
            f"label=external.rlinf.task={folder.name}",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    identifiers = result.stdout.split()
    if len(identifiers) != 1:
        raise RuntimeError(f"Expected one trajectory container, received {identifiers!r}.")
    descriptor = dict(container=identifiers[0], task=folder.name, tag=settings["tag"], ready_at=time.time())
    (folder / "native-container.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    return identifiers[0]
