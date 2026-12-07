"""Run fixed Science tools in a native RLinf ToolWorker and its Docker sandbox."""

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

from rlinf.agents.tool_call.schema import ToolChannelResponse
from rlinf.workers.agent.tool_worker import ToolWorker


def vision_argv(python, mode, epochs, learning_rate):
    subset = "public" if mode == "train" else "private"
    return [
        python, "/study/partition_vision_worker.py", "--mode", mode, "--steps", str(epochs),
        "--learning-rate", str(learning_rate), "--data-root", f"/benchmark/{subset}",
    ]


def read_result(stdout):
    for line in stdout.splitlines():
        if line.startswith("PARTITION_RESULT="):
            result = json.loads(line.removeprefix("PARTITION_RESULT="))
            if result["cuda_readback"] != 528 or result["cuda"] != 1:
                raise RuntimeError("The Science command failed the CUDA readback.")
            return result
    raise ValueError("The Science command produced no result record.")


def docker(args, timeout=25, *, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=check)


class ScienceToolWorker(ToolWorker):
    """Keep the author's GPU placement and execute the benchmark without EnvRouter."""

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.container = None
        self.request_processor = None

    def prepare(self, gpu):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(visible) != 1 or visible[0] not in (str(gpu["index"]), gpu["uuid"]):
            raise ValueError(f"RLinf assigned devices {visible!r}, expected {gpu['uuid']!r}.")
        self.container = f"{self.settings['tag']}-{gpu['index']}-{self._rank}"
        devices = [f"/dev/nvidia{gpu['minor']}", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]
        args = [
            "run", "--detach", "--pull=never", "--name", self.container, "--network", "none",
            "--label", f"external.rlinf.study={self.settings['tag']}", "--cpus", "2",
            "--memory", f"{self.settings.get('container_memory_mb', 16384)}m",
            "--env", f"CUDA_VISIBLE_DEVICES={gpu['uuid']}",
            "--env", "LD_LIBRARY_PATH=/usr/lib64:/usr/local/cuda/lib64",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "OMP_NUM_THREADS=2",
            "--env", "MKL_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=1",
            "--env", "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        ]
        for device in devices:
            if Path(device).exists():
                args.extend(("--device", device))
        for host, container in self.settings["driver_mounts"]:
            args.extend(("--volume", f"{host}:{container}:ro"))
        python_path = Path(self.settings["python"])
        mounts = [
            (self.settings["source"], "/study", "ro"),
            (self.settings["data"], "/benchmark", "ro"),
            (self.settings["output"], "/artifact", "rw"),
        ]
        for prefix in dict.fromkeys((python_path.parent.parent, python_path.resolve().parent.parent)):
            mounts.append((str(prefix), str(prefix), "ro"))
        if bootstrap := self.settings.get("bootstrap"):
            mounts.append((bootstrap, "/bootstrap", "ro"))
            args.extend(("--env", "PYTHONPATH=/bootstrap", "--env", "HF_HUB_OFFLINE=1"))
        for host, container, mode in mounts:
            args.extend(("--volume", f"{host}:{container}:{mode}"))
        docker([*args, self.settings["image"], "sleep", "infinity"])
        return {"index": gpu["index"], "uuid": gpu["uuid"], "container": self.container}

    def start_server(self):
        self.request_processor = asyncio.get_running_loop().create_task(self._process_requests())

    def stop_server(self):
        if self.request_processor is not None:
            self.request_processor.cancel()

    async def _process_requests(self):
        while True:
            request = await self.input_channel.get(async_op=True).async_wait()
            try:
                if request.request_type != "execute" or request.tool_name != "science":
                    raise ValueError("Invalid Science tool request.")
                row = await asyncio.to_thread(self._run_science, **request.tool_args)
                response = ToolChannelResponse(success=True, result=row)
            except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
                response = ToolChannelResponse(success=False, result=str(error))
            await self.output_channel.put(response, key=request.session_id, async_op=True).async_wait()

    def _run_science(self, task_id, mode, submitted_at):
        if not task_id.isdecimal():
            raise ValueError("Task IDs must be decimal.")
        if mode not in ("train", "verify"):
            raise ValueError(f"Invalid Science command {mode!r}.")
        started = time.time()
        if started - submitted_at > 165:
            raise TimeoutError("The Science request expired before tool execution.")
        artifact = Path(self.settings["output"]) / task_id
        artifact.mkdir(exist_ok=True)
        # Pass the task-specific checkpoint to the same command used by the PSRL arm.
        argv = vision_argv(self.settings["python"], mode, self.settings["epochs"], self.settings["learning_rate"])
        argv.extend(("--checkpoint", f"/artifact/{task_id}/model.pt"))
        result = docker(["exec", self.container, *argv], timeout=120, check=False)
        (artifact / f"{mode}.stdout").write_text(result.stdout)
        (artifact / f"{mode}.stderr").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f"Science command {task_id!r}/{mode!r} exited with {result.returncode!r}.")
        return {
            "task": task_id, "mode": mode, "submitted_at": submitted_at, "started_at": started,
            "finished_at": time.time(), "result": read_result(result.stdout),
        }

    def stop_science(self):
        if self.container:
            docker(["rm", "-f", self.container])
            self.container = None
