"""Verify native Science tool state across a physical GPU pool resize."""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path


async def probe(args):
    import ray
    from compare_rlinf_science_tools import driver_mounts, gpu_inventory
    from native_owned_cleanup import cleanup_owned, restore_cleanup_signal
    from paper_native_tool_pool import NativeToolPoolEndpoint
    from paper_science_tool_worker import native_pool_factory
    from rlinf.scheduler import Cluster

    settings = json.loads(args.settings.read_text())
    output = Path(settings["output"]).parent
    started = time.time()
    inventory = gpu_inventory()
    selected = [inventory[index] for index in settings["gpus"]]
    settings["driver_mounts"] = driver_mounts(selected[0]["driver"])
    pool = None
    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = "8"
    record = dict(status="running", started_at=started)

    async def verify_release(devices):
        containers = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"label=external.rlinf.study={settings['tag']}"],
            text=True,
            timeout=10,
        ).split()
        if containers:
            raise RuntimeError("Owned tool containers survived native group offload.")
        # This isolated probe assigns these cards exclusively to the tool component.
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).splitlines()
        if set(devices) & set(processes):
            raise RuntimeError("The exclusive tool GPU still has a CUDA process after offload.")
        return set(devices)

    try:
        cluster = Cluster(num_nodes=1)
        restore_cleanup_signal()
        nodes = [node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]]
        if nodes != [settings["node_ip"]]:
            raise RuntimeError("The native tool probe connected to an unexpected Ray node.")
        pool = NativeToolPoolEndpoint(
            native_pool_factory(settings, cluster, inventory), verify_release, slots=2, versions=settings["versions"]
        )
        state = await pool.quiesce()
        await pool.onload((selected[0]["uuid"],), state)
        await pool.resume(state)
        task = uuid.uuid4().hex
        payload = dict(task_id=task, benchmark="imageClassificationCifar10", epochs=2, learning_rate=0.001)
        train = await pool.execute(dict(payload, mode="train"))
        checkpoint = Path(settings["output"]) / task / "artifact/model.pt"
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        await pool.quiesce()
        queued = asyncio.create_task(pool.execute(dict(payload, mode="verify")))
        await asyncio.sleep(0)
        state = await pool.quiesce()
        await pool.offload()
        old_released = await pool.released_devices()
        await pool.onload(tuple(gpu["uuid"] for gpu in selected[1:]), state)
        await pool.resume(state)
        verify = await queued
        if verify["gpu_uuid"] == train["gpu_uuid"]:
            raise RuntimeError("The continuation did not move to another physical GPU.")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
            raise RuntimeError("Read only verification changed the Science checkpoint.")
        state = await pool.quiesce()
        await pool.offload()
        record.update(
            status="pass",
            train=train,
            verify=verify,
            old_released=sorted(old_released),
            new_released=sorted(await pool.released_devices()),
            checkpoint_sha256=checkpoint_hash,
            kind="real_gpu",
            mechanism="native_tool_pool_migration",
            slots_before=2,
            slots_after=2,
            scope="One Science train command and one verify command. Zero policy training steps.",
        )
    except BaseException as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record["cleanup"] = cleanup_owned(settings["tag"])
        if not record["cleanup"]["complete"]:
            record["status"] = "failed_cleanup"
        ray.shutdown()
        record["finished_at"] = time.time()
        (output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    if record["status"] != "pass":
        raise RuntimeError("The native tool migration acceptance did not complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        asyncio.run(probe(args))
    else:
        import ray
        from native_owned_cleanup import restore_cleanup_signal
        from run_rlinf_science_dynamic import stop_process

        settings = json.loads(args.settings.read_text())
        os.environ.pop("RAY_ADDRESS", None)
        ray_dir = "/tmp/pt-" + uuid.uuid4().hex[:8]
        os.environ["RAY_TMPDIR"] = ray_dir
        context = ray.init(
            address="local",
            _node_ip_address=settings["node_ip"],
            _temp_dir=ray_dir,
            num_gpus=8,
            num_cpus=16,
            include_dashboard=False,
        )
        restore_cleanup_signal()
        process = None
        try:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--serve", "--settings", str(args.settings.resolve())],
                env=dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"]),
                start_new_session=True,
            )
            if process.wait(timeout=350):
                raise RuntimeError("The native tool service acceptance failed.")
        finally:
            stop_process(process)
            ray.shutdown()
