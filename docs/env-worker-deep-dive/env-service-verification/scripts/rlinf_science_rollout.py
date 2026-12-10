"""Connect portable Science trajectories to the original RLinf scheduler."""

import asyncio
import json
import time
import uuid
from pathlib import Path

from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker
from rlinf_vision_pool import run_tool
from science_multiturn_state import ScienceTrajectory
from science_rollout_result import make_rollout_result


class ScienceVLLMWorker(VLLMWorker):
    """Keep author migration and scaling while carrying tool continuation state."""

    async def rollout(self, input_channel, output_channel):
        self.science_draining = False
        self.science_in_rollout = True
        try:
            before = dict(getattr(self, "_timer_metrics", {}))
            started = time.monotonic()
            result = await super().rollout(input_channel, output_channel)
            if self._cfg.science.get("author_profile", False):
                from author_cost_probe import record

                record(self, "rollout", before, time.monotonic() - started)
            bridge = getattr(self, "science_bridge", None)
            if bridge is not None and not (self._placement.is_collocated or self._placement.is_auto):
                from science_env_bridge import rpc

                await rpc(self._cfg.science.socket, "barrier", rank=self._rank, version=bridge.version)
            return result
        finally:
            self.science_in_rollout = False

    async def init_worker(self):
        await super().init_worker()
        if self._cfg.science.get("env_backend", False):
            from science_env_bridge import NativeEngineBridge

            self.science_bridge = NativeEngineBridge(self)
            await self.science_bridge.start()

    async def sync_model_from_actor(self):
        bridge = getattr(self, "science_bridge", None)
        if bridge is None:
            result = await super().sync_model_from_actor()
            self.science_native_version = getattr(self, "science_native_version", 0) + 1
            return result
        bridge.ensure_healthy()
        bridge.ready = False
        bridge._gpu_sync_active = True
        try:
            async with bridge._gpu_control.operation():
                await super().sync_model_from_actor()
                bridge.sleeping = False
                bridge._gpu_weights_valid = True
                bridge.version += 1
        except BaseException as error:
            await bridge.quarantine("weight_sync", error)
            raise
        finally:
            bridge._gpu_sync_active = False
        if not (self._placement.is_collocated or self._placement.is_auto):
            await bridge.set_env_partition_state("resident")
            bridge.ready = True

    async def onload_kv_cudagraph(self):
        bridge = getattr(self, "science_bridge", None)
        if bridge is not None:
            bridge.ensure_healthy()
        try:
            await super().onload_kv_cudagraph()
        except BaseException as error:
            if bridge is not None:
                await bridge.quarantine("kv_restore", error)
            raise
        if bridge is not None:
            await bridge.set_env_partition_state("resident")
            bridge.ready = True

    async def offload_engine(self):
        bridge = getattr(self, "science_bridge", None)
        if bridge is None:
            return await super().offload_engine()
        from science_env_bridge import rpc

        bridge.ensure_healthy()
        if getattr(self, "science_in_rollout", False):
            await rpc(self._cfg.science.socket, "barrier", rank=self._rank, version=bridge.version)
        bridge.ready = False
        try:
            async with bridge._gpu_control.operation():
                await super().offload_engine()
                bridge.sleeping = True
                bridge._gpu_weights_valid = False
        except BaseException as error:
            await bridge.quarantine("native_offload", error)
            raise

    async def abort_generation(self):
        self.science_draining = True
        await super().abort_generation()

    async def _async_generate_group(self, group):
        if not hasattr(group, "science_states"):
            spec = json.loads(group.answer[0])
            group.science_states = [
                ScienceTrajectory(
                    task={"id": uuid.uuid4().hex, "benchmark": spec["benchmark"],
                          "epochs": spec["epochs"], "learning_rate": 0.001},
                    prompt=list(group.input_ids), max_turn_tokens=self._sampling_params.max_tokens,
                )
                for _ in range(group.group_size)
            ]
        group.idx_aborted.clear()

        async def generate(ids, remaining):
            if self._cfg.science.get("env_backend", False):
                from science_env_bridge import rpc

                result = await rpc(self._cfg.science.socket, "generate", ids=ids, remaining=remaining)
                return result["tokens"], result["finished"]
            from science_native_generation import generate_native

            return await generate_native(self, ids, remaining)

        async def tool(task, mode):
            if self._cfg.science.get("formal_tools", False) or self._cfg.science.get("env_backend", False):
                from science_env_bridge import rpc
                from science_tool_jobs import portable_tool

                return await portable_tool(
                    rpc, self._cfg.science.socket, task, mode,
                    lambda: getattr(self, "science_draining", False),
                )
            return await run_tool(
                self._cfg.science.socket, 1500,
                task_id=task["id"], mode=mode, submitted_at=time.time(),
                benchmark=task["benchmark"], epochs=task["epochs"],
                learning_rate=task["learning_rate"],
            )

        async def one(index, state):
            if state.complete:
                return
            done = await state.advance(
                generate=generate, tool=tool,
                encode=lambda s: self._tokenizer.encode(s, add_special_tokens=False),
                decode=self._tokenizer.decode,
                draining=lambda: getattr(self, "science_draining", False),
            )
            if done and (self._cfg.science.get("env_backend", False)
                         or self._cfg.science.get("formal_tools", False)):
                from science_env_bridge import rpc

                await rpc(self._cfg.science.socket, "finish", task_id=state.task["id"])
            (group.idx_completed if done else group.idx_aborted).add(index)

        await asyncio.gather(*(one(i, state) for i, state in enumerate(group.science_states)))
        return group

    def make_science_result(self, group):
        states = group.science_states
        result = make_rollout_result(states)
        path = Path(self._cfg.science.output) / "trajectories"
        path.mkdir(exist_ok=True)
        for state in states:
            row = {"task": state.task, "tokens": state.tokens, "response_mask": state.mask,
                   "tools": state.tools, "model_requests": state.requests,
                   "migration_boundaries": state.migrations, "finished_at": time.time()}
            (path / f"{state.task['id']}.json").write_text(json.dumps(row, indent=2) + "\n")
        return result
