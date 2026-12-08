"""Execute portable Science commands in native RLinf tool workers."""

import time
import uuid
from pathlib import Path

from rlinf_science_tool_worker import ScienceToolWorker, docker, read_result


class PaperScienceToolWorker(ScienceToolWorker):
    """Retain task checkpoints while a native worker group changes devices."""

    def prepare_slots(self, slots):
        self.gpu = slots[self._rank]
        return self.prepare(self.gpu)

    def execute_science(self, payload):
        task = payload["task_id"]
        mode = payload["mode"]
        benchmark = payload["benchmark"]
        epochs = payload["epochs"]
        learning_rate = payload["learning_rate"]
        if uuid.UUID(hex=task).hex != task or mode not in ("train", "verify"):
            raise ValueError("Invalid Science task identity or mode.")
        if benchmark not in self.settings["benchmarks"] or not 1 <= epochs <= 1024:
            raise ValueError("Invalid Science benchmark or work amount.")
        if learning_rate not in (0.0003, 0.001, 0.003):
            raise ValueError("Invalid Science learning rate.")
        folder = Path(self.settings["output"]) / task
        folder.mkdir(exist_ok=True, parents=True)
        subset = "public" if mode == "train" else "private"
        argv = [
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
            f"/artifact/{task}/artifact/model.pt",
        ]
        started = time.time()
        try:
            result = docker(
                ["exec", "--env", f"CUDA_VISIBLE_DEVICES={self.gpu['uuid']}", self.container, *argv],
                timeout=self.settings["command_timeout_s"],
                check=False,
            )
        except BaseException:
            docker(["rm", "-f", self.container])
            self.container = None
            raise
        (folder / f"{mode}.stdout").write_text(result.stdout)
        (folder / f"{mode}.stderr").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f"Science command exited with status {result.returncode!r}.")
        return dict(
            result=read_result(result.stdout),
            gpu_uuid=self.gpu["uuid"],
            started_at=started,
            finished_at=time.time(),
            task_id=task,
            mode=mode,
        )


def native_pool_factory(settings, cluster, inventory):
    """Bind the endpoint factory to the author's actual worker group launcher."""
    import asyncio

    from rlinf.scheduler import FlexiblePlacementStrategy

    devices = {gpu["uuid"]: gpu for gpu in inventory.values()}
    generation = 0

    async def create(mapping):
        nonlocal generation
        slots = [devices[identity] for identity in mapping]
        # The author sorts flexible placements by hardware rank before assigning worker ranks.
        slots.sort(key=lambda gpu: gpu["index"])
        placement = FlexiblePlacementStrategy([[gpu["index"]] for gpu in slots])
        generation += 1
        group = PaperScienceToolWorker.create_group(settings).launch(
            cluster,
            placement,
            name=f"{settings['tag']}-generation-{generation}",
        )
        try:
            await asyncio.to_thread(group.prepare_slots(slots).wait)
        except BaseException:
            try:
                await asyncio.to_thread(group.stop_science().wait)
            finally:
                await asyncio.to_thread(group._close)
            raise
        return group

    return create
