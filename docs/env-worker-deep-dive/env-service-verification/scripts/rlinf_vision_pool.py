"""Connect the fixed Science vision protocol to an independent RLinf tool pool."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


async def run_tool(socket_path, timeout, **payload):
    """Send one structured Science action and receive its GPU result."""
    async with asyncio.timeout(timeout):
        while True:
            try:
                reader, writer = await asyncio.open_unix_connection(socket_path)
                break
            except FileNotFoundError:
                await asyncio.sleep(0.2)
        try:
            writer.write(json.dumps(payload).encode() + b"\n")
            await writer.drain()
            response = json.loads(await reader.readline())
        finally:
            writer.close()
            await writer.wait_closed()
    if "error" in response:
        raise RuntimeError(response["error"])
    return response


class ToolPoolProcess:
    """Start the author tool service beside the PSRL driver and own its teardown."""

    def __init__(self, settings, folder, ray_address):
        self.settings = settings
        self.folder = folder
        self.ray_address = ray_address
        self.process = None
        self.ready_deadline = None
        self.workers = None

    def launch(self):
        config = self.folder / "rlinf-tools.json"
        config.write_text(json.dumps(self.settings, indent=2) + "\n")
        env = dict(os.environ, RAY_ADDRESS=self.ray_address, RAY_DEDUP_LOGS="0")
        source = Path(self.settings["source"])
        env["RLINF_CODE_WORKING_DIR"] = str(source / "rlinf-author" / "rlinf")
        env["PYTHONPATH"] = os.pathsep.join((str(source / "rlinf-author"), str(source), env.get("PYTHONPATH", "")))
        with (self.folder / "rlinf-tools.log").open("w") as log:
            self.process = subprocess.Popen(
                [sys.executable, str(source / "rlinf_vision_pool.py"), str(config)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.ready_deadline = time.monotonic() + 180

    def ready_workers(self):
        ready = self.folder / "rlinf-tool-workers.json"
        if self.process.poll() is not None:
            raise RuntimeError("The RLinf tool pool exited.")
        if self.workers is not None:
            return self.workers
        if ready.is_file():
            self.workers = json.loads(ready.read_text())
            return self.workers
        if time.monotonic() >= self.ready_deadline:
            raise TimeoutError("The RLinf tool pool setup exceeded its budget.")
        return None

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=28)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=8)
        label = f"external.rlinf.study={self.settings['tag']}"
        ids = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"label={label}"],
            text=True,
            timeout=10,
        ).split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], check=True, timeout=15, capture_output=True)
        Path(self.settings["socket"]).unlink(missing_ok=True)
        return {"containers_removed_after_stop": ids}


async def serve(settings):
    # Keep the author imports in the service. The training driver uses Unix sockets.
    import importlib.util

    import ray
    from compare_rlinf_science_tools import driver_mounts, gpu_inventory
    from rlinf.agents.tool_call.schema import ToolChannelRequest
    from rlinf.scheduler import Channel, Cluster, FlexiblePlacementStrategy
    from rlinf_science_tool_worker import ScienceToolWorker, docker, read_result

    class VisionToolWorker(ScienceToolWorker):
        """Give each RLinf worker one independently capped Docker sandbox."""

        def prepare_slots(self, slots):
            self.gpu = slots[self._rank]
            if settings.get("container_lifecycle") == "trajectory":
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                if visible not in ([str(self.gpu["index"])], [self.gpu["uuid"]]):
                    raise RuntimeError(f"Unexpected tool device assignment {visible!r}.")
                return dict(index=self.gpu["index"], uuid=self.gpu["uuid"], container=None)
            return self.prepare(self.gpu)

        def _run_science(self, task_id, mode, submitted_at, benchmark, epochs, learning_rate):
            if uuid.UUID(hex=task_id).hex != task_id or mode not in ("train", "verify"):
                raise ValueError("Invalid Science action.")
            if benchmark not in settings["benchmarks"] or not 1 <= epochs <= 1024:
                raise ValueError("Invalid Science benchmark or epoch count.")
            if learning_rate not in (0.0003, 0.001, 0.003):
                raise ValueError("Invalid Science learning rate.")
            folder = Path(self.settings["output"]) / task_id
            model = f"/artifact/{task_id}/artifact/model.pt"
            container = self.container
            if settings.get("container_lifecycle") == "trajectory":
                descriptor = json.loads((folder / "native-container.json").read_text())
                container = descriptor["container"]
                if descriptor["task"] != task_id or descriptor["tag"] != settings["trajectory_tag"]:
                    raise RuntimeError("The trajectory container descriptor has the wrong owner.")
                inspected = json.loads(docker(["inspect", container]).stdout)[0]
                labels = inspected["Config"].get("Labels") or {}
                if (
                    labels.get("external.rlinf.task") != task_id
                    or labels.get("external.rlinf.study") != settings["trajectory_tag"]
                ):
                    raise RuntimeError("The trajectory container labels have the wrong owner.")
                model = "/artifact/model.pt"
            subset = "public" if mode == "train" else "private"
            args = [
                self.settings["python"],
                "/study/partition_worker.py",
                "--mode",
                mode,
                "--steps",
                str(epochs),
                "--learning-rate",
                str(learning_rate),
                "--data-root",
                f"/benchmark/{benchmark}/{subset}",
                "--checkpoint",
                model,
            ]
            if container is None:
                raise RuntimeError("The RLinf sandbox is no longer available.")
            admitted_at = time.time()
            if admitted_at - submitted_at > self.settings["wait_timeout_s"]:
                raise TimeoutError("The Science request expired in the RLinf queue.")
            try:
                run = docker(
                    ["exec", "--env", f"CUDA_VISIBLE_DEVICES={self.gpu['uuid']}", container, *args],
                    timeout=self.settings["command_timeout_s"],
                    check=False,
                )
            except subprocess.TimeoutExpired:
                docker(["rm", "-f", container])
                raise
            finished_at = time.time()
            (folder / f"{mode}.stdout").write_text(run.stdout)
            (folder / f"{mode}.stderr").write_text(run.stderr)
            if run.returncode:
                raise RuntimeError(f"Science tool exited with status {run.returncode!r}.")
            return {
                "result": read_result(run.stdout),
                "admission": {
                    "allocator": "rlinf_static_tools",
                    "capacity_released": True,
                    "unit_id": f"gpu-{self.gpu['index']}",
                    "gpu_uuids": [self.gpu["uuid"]],
                    "requested_at": submitted_at,
                    "admitted_at": admitted_at,
                    "command_finished_at": finished_at,
                    "released_at": finished_at,
                },
            }

    cluster = Cluster(num_nodes=1)
    nodes = [node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]]
    if nodes != [settings["node_ip"]]:
        raise RuntimeError(f"The RLinf tool pool saw unexpected Ray nodes {nodes!r}.")
    devices = gpu_inventory()
    available = [devices[index] for index in sorted(settings["gpus"])]
    settings["driver_mounts"] = driver_mounts(available[0]["driver"])
    slots = [gpu for gpu in available for _ in range(settings["slots_per_gpu"])]
    placement = FlexiblePlacementStrategy([[gpu["index"]] for gpu in slots])
    group = VisionToolWorker.create_group(settings).launch(cluster, placement, name=settings["tag"])
    socket_path = Path(settings["socket"])
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    try:
        assignments = await asyncio.to_thread(group.prepare_slots(slots).wait)
        requests = Channel.create(f"{settings['tag']}-requests")
        responses = Channel.create(f"{settings['tag']}-responses")
        await asyncio.to_thread(group.init_worker(requests, responses).wait)
        await asyncio.to_thread(group.start_server().wait)

        async def handle(reader, writer):
            try:
                payload = json.loads(await reader.readline())
                key = uuid.uuid4().hex
                request = ToolChannelRequest(
                    session_id=key,
                    request_type="execute",
                    tool_name="science",
                    tool_args=payload,
                )
                timeout = settings["wait_timeout_s"] + settings["command_timeout_s"] + 5
                async with asyncio.timeout(timeout):
                    await requests.put(request, async_op=True).async_wait()
                    answer = await responses.get(key=key, async_op=True).async_wait()
                reply = answer.result if answer.success else {"error": answer.result}
            except (ValueError, OSError, TimeoutError, RuntimeError) as error:
                reply = {"error": repr(error)}
            try:
                writer.write(json.dumps(reply).encode() + b"\n")
                await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_unix_server(handle, path=socket_path)
        socket_path.chmod(0o600)
        ready = Path(settings["output"]).parent / "rlinf-tool-workers.json"
        temporary = ready.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "author_source": importlib.util.find_spec("rlinf").origin,
                    "author_commit": settings["author_commit"],
                    "assignments": assignments,
                    "slots_per_gpu": settings["slots_per_gpu"],
                    "ray_nodes": nodes,
                    "ready_at": time.time(),
                },
                indent=2,
            )
            + "\n"
        )
        temporary.replace(ready)
        async with server:
            await stop.wait()
    finally:
        try:
            await asyncio.to_thread(group.stop_server().wait)
            await asyncio.to_thread(group.stop_science().wait)
        finally:
            await asyncio.to_thread(group._close)
            socket_path.unlink(missing_ok=True)
            ray.shutdown()


if __name__ == "__main__":
    asyncio.run(serve(json.loads(Path(sys.argv[1]).read_text())))
