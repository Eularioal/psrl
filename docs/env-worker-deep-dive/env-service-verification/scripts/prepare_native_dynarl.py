"""Freeze native RLinf controls and a separately named Algorithm 1 reconstruction."""

import argparse
import difflib
import json
import shutil
from pathlib import Path

import yaml

from experiment_source import manifest
from prepare_rlinf_science_dynamic import SCRIPTS, main as prepare_native, write
from prepare_vision_fleet import replace_once


def prepare(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare_native(args)
    root = args.output.resolve()
    source = root / "source"
    author = source / "rlinf-author"
    originals = {str(p.relative_to(source)): p.read_text() for p in source.rglob("*.py")}
    for name in ("native_dynarl_policy.py", "native_dynarl_runtime.py", "native_trajectory_lifecycle.py", "native_owned_cleanup.py"):
        shutil.copy2(SCRIPTS / name, source / name)
    runner = source / "run_rlinf_science_dynamic.py"
    content = runner.read_text()
    start = content.index('        ids = []\n', content.index('    finally:', content.index('def run_arm(')))
    end = content.index('        ray.shutdown()\n', start)
    runner.write_text(content[:start] + '''        from native_owned_cleanup import cleanup_owned
        status["container_cleanup"] = cleanup_owned(settings["tag"])
''' + content[end:])
    replace_once(runner, '        if status["status"] == "completed_workload" and final["idle"]:',
                 '        if status["status"] == "completed_workload" and final["idle"] and status["container_cleanup"]["complete"]:')
    replace_once(runner, '        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]',
                 '''        from native_owned_cleanup import restore_cleanup_signal
        restore_cleanup_signal()
        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]''')
    manager = author / "rlinf/scheduler/dynamic_scheduler/manager.py"
    manager.write_text(manager.read_text() + "\nfrom native_dynarl_runtime import install_manager\ninstall_manager(globals())\n")
    compute = author / "rlinf/workers/megatron_worker.py"
    compute.write_text(compute.read_text() + "\nfrom native_dynarl_runtime import instrument_compute\ninstrument_compute(MegatronWorker)\n")
    rollout = source / "rlinf_science_rollout.py"
    rollout.write_text(rollout.read_text() + "\nfrom native_dynarl_runtime import instrument_rollout\ninstrument_rollout(ScienceVLLMWorker)\n")
    replace_once(rollout, '        self.science_draining = False',
                 '        self.science_draining = False\n        self._native_tool_waiters = set()')
    replace_once(rollout, '        await super().abort_generation()',
                 '''        await asyncio.gather(*(
            run_tool(self._cfg.science.socket, 20, cancel_wait=task)
            for task in tuple(self._native_tool_waiters)
        ))
        await super().abort_generation()''')
    replace_once(rollout, '''            return await run_tool(
                self._cfg.science.socket, 1500,
                task_id=task["id"], mode=mode, submitted_at=time.time(),
                benchmark=task["benchmark"], epochs=task["epochs"],
                learning_rate=task["learning_rate"],
            )''', '''            from native_trajectory_lifecycle import AdmissionDeferred
            if self.science_draining:
                raise AdmissionDeferred("Move a command that has not been submitted.")
            call_id = uuid.uuid4().hex
            self._native_tool_waiters.add(call_id)
            try:
                result = await run_tool(
                    self._cfg.science.socket, 1500,
                    task_id=task["id"], mode=mode, submitted_at=time.time(), native_request_id=call_id,
                    benchmark=task["benchmark"], epochs=task["epochs"],
                    learning_rate=task["learning_rate"],
                )
                if result.get("deferred_for_migration"):
                    raise AdmissionDeferred("Move the pending command with its trajectory.")
                return result
            finally:
                self._native_tool_waiters.discard(call_id)''')
    replace_once(rollout, '''            done = await state.advance(
                generate=generate, tool=tool,
                encode=lambda s: self._tokenizer.encode(s, add_special_tokens=False),
                decode=self._tokenizer.decode,
                draining=lambda: getattr(self, "science_draining", False),
            )''', '''            from native_trajectory_lifecycle import AdmissionDeferred
            try:
                done = await state.advance(
                    generate=generate, tool=tool,
                    encode=lambda s: self._tokenizer.encode(s, add_special_tokens=False),
                    decode=self._tokenizer.decode,
                    draining=lambda: getattr(self, "science_draining", False),
                )
            except AdmissionDeferred:
                state.migrations += 1
                done = False''')
    replace_once(rollout, '            (group.idx_completed if done else group.idx_aborted).add(index)',
                 '''            if done and not self._cfg.science.get("env_backend", False):
                await run_tool(self._cfg.science.socket, 40, lifecycle_finish=state.task["id"])
            (group.idx_completed if done else group.idx_aborted).add(index)''')
    worker = source / "rlinf_science_tool_worker.py"
    replace_once(worker, '        self.container = f"{self.settings[\'tag\']}-{gpu[\'index\']}-{self._rank}"',
                 '        self.container = f"{self.settings[\'tag\']}-{self._native_task_id}"')
    replace_once(worker, '        devices = [f"/dev/nvidia{gpu[\'minor\']}", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]',
                 '''        from compare_rlinf_science_tools import gpu_inventory
        inventory = gpu_inventory()
        devices = [f"/dev/nvidia{inventory[index]['minor']}" for index in self.settings["gpus"]]
        devices += ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]''')
    replace_once(worker, '            "--label", f"external.rlinf.study={self.settings[\'tag\']}", "--cpus", "2",',
                 '''            "--label", f"external.rlinf.study={self.settings['tag']}",
            "--label", f"external.rlinf.task={self._native_task_id}", "--cpus", "2",''')
    pool = source / "rlinf_vision_pool.py"
    replace_once(pool, '            if settings.get("container_lifecycle") == "trajectory":\n                descriptor =',
                 '''            if settings.get("container_lifecycle") == "trajectory":
                from native_trajectory_lifecycle import ensure_container
                if mode == "train":
                    ensure_container(self, task_id)
                descriptor =''')
    # All trajectories share the mounted artifact root but use unique checkpoint paths.
    replace_once(pool, '                model = "/artifact/model.pt"',
                 '                model = f"/artifact/{task_id}/artifact/model.pt"')
    start = pool.read_text().index('        checked = set()')
    end = pool.read_text().index('        requests = Channel.create(', start)
    pool.write_text(pool.read_text()[:start] + pool.read_text()[end:])
    replace_once(pool, '        async def handle(reader, writer):',
                 '''        from native_trajectory_lifecycle import AdmissionDeferred, NativeTrajectorySlots
        lifecycle = NativeTrajectorySlots(settings)

        async def handle(reader, writer):''')
    replace_once(pool, '                key = uuid.uuid4().hex',
                 '''                if "cancel_wait" in payload:
                    reply = lifecycle.cancel_wait(payload["cancel_wait"])
                    writer.write(json.dumps(reply).encode() + b"\\n")
                    await writer.drain()
                    writer.close()
                    return
                if "lifecycle_finish" in payload:
                    reply = await lifecycle.finish(payload["lifecycle_finish"])
                    writer.write(json.dumps(reply).encode() + b"\\n")
                    await writer.drain()
                    writer.close()
                    return
                try:
                    await lifecycle.before(payload)
                except AdmissionDeferred:
                    writer.write(json.dumps({"deferred_for_migration": True}).encode() + b"\\n")
                    await writer.drain()
                    writer.close()
                    return
                call_id = payload.pop("native_request_id")
                key = uuid.uuid4().hex''')
    replace_once(pool, '                reply = answer.result if answer.success else {"error": answer.result}',
                 '                lifecycle.complete_command(call_id)\n'
                 '                reply = answer.result if answer.success else {"error": answer.result}')
    for name in ("rlinf_dynamic", "rlinf_static"):
        arm = root / name
        cfg = yaml.safe_load((arm / "config.yaml").read_text())
        cfg["data"]["rollout_batch_size"] = args.groups
        cfg["science"]["native_dynarl"] = {"enabled": False}
        (arm / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        settings = json.loads((arm / "tools.json").read_text())
        settings.update(container_lifecycle="trajectory", trajectory_tag=settings["tag"], trajectory_slots=8)
        write(arm / "tools.json", settings)
    target = root / "dynarl_native"
    shutil.copytree(root / "rlinf_dynamic", target)
    cfg = yaml.safe_load((target / "config.yaml").read_text())
    cfg["runner"].update(output_dir=str(target), experiment_name="dynarl_native")
    cfg["science"].update(output=str(target), socket=cfg["science"]["socket"] + "-dynarl")
    cfg["science"]["native_dynarl"] = {"enabled": True, "window_s": 4.0, "profile": str(args.profile.resolve())}
    (target / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    settings = json.loads((target / "tools.json").read_text())
    settings.update(output=str(target / "episodes"), tag=settings["tag"] + "-dynarl",
                    socket=cfg["science"]["socket"])
    settings["trajectory_tag"] = settings["tag"]
    write(target / "tools.json", settings)
    rows = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
    with (root / "tasks.jsonl").open("w") as stream:
        for index in range(args.groups * args.steps):
            row = dict(rows[index % len(rows)])
            row["prompt"] = f"Science task {index}:" + row["prompt"].split(":", 1)[1]
            stream.write(json.dumps(row) + "\n")
    patch = []
    for filename, before in originals.items():
        after = (source / filename).read_text()
        if before != after:
            patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                             fromfile="author-runtime/" + filename, tofile="reconstruction/" + filename))
    (root / "native-reconstruction.patch").write_text("".join(patch))
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(arms=["rlinf_static", "rlinf_dynamic", "dynarl_native"], groups_per_step=args.groups,
                    expected={"trajectories": args.groups * args.steps * 2,
                              "commands": args.groups * args.steps * 4,
                              "logical_model_requests": args.groups * args.steps * 6},
                    source_manifest=manifest(source), scheduler_unchanged=False,
                    max_arm_s=3000, max_queue_s=9600,
                    baseline_identity="Paper Algorithm 1 reconstruction on native RLinf. Not author released Algorithm 1 code.",
                    container_lifecycle="Fresh per trajectory, no cross trajectory reuse. Science adapter choice, not a paper claim.",
                    policy_scope="Native rollout to actor transfers. Author preprocessing, inference release, migration and resharding retained. "
                                 "No EnvRouter, GPU sharing, environment borrowing or PSRL container pool.",
                    profiling_scope="Separate calibration trajectories. Measured stage progress and forward/backward time. "
                                    "Explicit log-linear ridge regression, updated from past runtime samples. "
                                    "Single GPU replicas and a fixed inference stage. Algorithm 2 not reconstructed.")
    write(root / "protocol.json", protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--groups", type=int, default=48)
    prepare(parser.parse_args())
