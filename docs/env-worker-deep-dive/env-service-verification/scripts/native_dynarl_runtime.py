"""Measure native RLinf stages and attach the paper planner to native migration."""

import asyncio
import functools
import json
import time
from pathlib import Path

from native_dynarl_policy import NativePlanner


def emit(config, name, row):
    folder = Path(config.runner.output_dir) / "native-profile"
    folder.mkdir(exist_ok=True)
    with (folder / f"{name}.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(at=time.time(), **row)) + "\n")


def read_rows(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def instrument_rollout(cls):
    original = cls.rollout

    @functools.wraps(original)
    async def rollout(self, *args, **kwargs):
        async def sample():
            while True:
                engine = self._async_engine
                loggers = [logger for group in engine.stat_loggers for logger in group]
                stats = [logger.last_scheduler_stats for logger in loggers if hasattr(logger, "last_scheduler_stats")]
                if len(stats) != 1:
                    raise RuntimeError("Native profiling requires one measured vLLM scheduler per replica.")
                stat = stats[0]
                sleeping = await engine.is_sleeping()
                emit(self._cfg, f"kv-{self._rank}", {
                    "rank": self._rank, "sleeping": sleeping,
                    "kv": float(stat.gpu_cache_usage) if stat.num_running_reqs else 0.0,
                    "running": stat.num_running_reqs, "waiting": stat.num_waiting_reqs,
                    "length": getattr(self, "_native_mean_length", 256.0),
                })
                await asyncio.sleep(1)

        sampler = asyncio.create_task(sample())
        try:
            result = await original(self, *args, **kwargs)
            if sampler.done():
                sampler.result()
            return result
        finally:
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)

    generate = cls.generate

    @functools.wraps(generate)
    async def measured_generate(self, *args, **kwargs):
        result = await generate(self, *args, **kwargs)
        inputs = kwargs.get("input_ids", [])
        if result and result[0] is not None:
            lengths = [len(output.token_ids) for output in result[0].outputs]
            if lengths:
                self._native_mean_length = len(inputs) + sum(lengths) / len(lengths)
        return result

    cls.rollout = rollout
    cls.generate = measured_generate


def instrument_compute(cls):
    for name in ("run_forward_backward", "run_forward_backward_iterator"):
        original = getattr(cls, name)

        def wrap(function, method_name):
            @functools.wraps(function)
            def measured(self, *args, **kwargs):
                import torch
                from megatron.core import parallel_state

                torch.cuda.synchronize()
                started = time.monotonic()
                result = function(self, *args, **kwargs)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - started
                if self._rank == 0:
                    dp = parallel_state.get_data_parallel_world_size()
                    count = self.num_microbatches * dp
                    forward = kwargs.get("forward_only", args[1] if len(args) > 1 else method_name == "run_forward_backward")
                    component = "inference" if forward else "actor"
                    emit(self.cfg, f"compute-{component}", {
                        "component": component, "resources": dp,
                        "queue": count, "length": self.cfg.runner.seq_length,
                        "rate": count / elapsed, "elapsed_s": elapsed,
                        "scope": "Measured forward/backward call, including native pipeline data waits",
                    })
                return result
            return measured

        setattr(cls, name, wrap(original, name))


def install_manager(namespace):
    cls = namespace["RolloutManager"]
    original_report, original_policy = cls.report, cls.migrate_policy

    def planner(self):
        if not hasattr(self, "_paper_planner"):
            config = self.cfg.science.get("native_dynarl", {})
            profile = config.get("profile")
            observations = json.loads(Path(profile).read_text())["observations"] if profile else []
            self._paper_planner = NativePlanner(observations, window_s=config.get("window_s", 4.0))
            self._paper_last_samples = {}
        return self._paper_planner

    @functools.wraps(original_report)
    async def report(self):
        result = await original_report(self)
        now = time.time()
        model = planner(self)
        folder = Path(self.cfg.runner.output_dir) / "native-profile"
        latest = {}
        for rank in self._get_running_instances():
            rows = read_rows(folder / f"kv-{rank}.jsonl")
            if rows:
                latest[rank] = rows[-1]
        previous = getattr(self, "_paper_progress", None)
        completed = self.total_tasks - self.running_tasks
        length = sum(row["length"] for row in latest.values()) / max(len(latest), 1)
        if previous and previous[2] == self.current_instance_num and completed > previous[1] and length > 0:
            observation = {"component": "rollout", "resources": self.current_instance_num,
                           "queue": max(self.running_tasks, 1), "length": length,
                           "rate": (completed - previous[1]) / (now - previous[0])}
            model.models["rollout"].observe(observation)
            emit(self.cfg, "rollout-progress", observation)
        self._paper_progress = (now, completed, self.current_instance_num)
        self._paper_length = max(length, 1)
        # Keep observations at their original sample times, never fill a telemetry gap with idle values.
        by_second = {}
        for rank in self._get_running_instances():
            for row in read_rows(folder / f"kv-{rank}.jsonl"):
                second = int(row["at"])
                if row["at"] >= now - model.window_s - 2 and not row["sleeping"]:
                    by_second.setdefault(second, {})[rank] = row["kv"]
        for second, values in sorted(by_second.items()):
            if len(values) == self.current_instance_num and second > getattr(self, "_paper_last_second", -1):
                model.sample(float(second), values)
                self._paper_last_second = second
        return result

    def policy(self, train_iter):
        if not self.cfg.science.get("native_dynarl", {}).get("enabled", False):
            return original_policy(self, train_iter)
        state = namespace["get_global_scheduer_state"]()
        if self.model_parallel_size != 1:
            raise ValueError("The native reconstruction currently requires single GPU replicas.")
        model = planner(self)
        # Add measured compute observations before this decision without consuming test future data.
        folder = Path(self.cfg.runner.output_dir) / "native-profile"
        for component in ("actor", "inference"):
            rows = read_rows(folder / f"compute-{component}.jsonl")
            count = self._paper_last_samples.get(component, 0)
            for row in rows[count:]:
                model.models[component].observe(row)
            self._paper_last_samples[component] = len(rows)
        decision = model.choose(
            time.time(), rollout=self.current_instance_num,
            actor=state.get_component_instance_num("actor"),
            inference=max(state.get_component_instance_num("inference"), 1),
            valid_actor_sizes=state.actor_valid_dp_sizes,
            queue=max(self.running_tasks, 1), length=self._paper_length,
        )
        emit(self.cfg, "decisions", dict(train_iter=train_iter, **decision))
        return decision["release"]

    cls.report, cls.migrate_policy = report, policy
