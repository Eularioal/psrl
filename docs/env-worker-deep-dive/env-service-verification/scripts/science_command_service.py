"""Share managed Science containers across real PSRL agent commands on one node."""

import asyncio
import json
import shlex
import time
import uuid
from pathlib import Path

from compare_science_environment_pool import (
    check_artifact,
    command,
    controlled_reset,
    read_result,
    seal_or_check_artifact,
)


class ScienceCommandService:
    """Own a bounded pool for trusted, file-restorable Science actions."""

    def __init__(self, settings):
        self.settings = settings
        self.pool = None
        self.executor = None
        self.setup_lock = asyncio.Lock()
        self.closing = False
        self.events = []
        self.warm_error = None

    async def _setup(self):
        async with self.setup_lock:
            if self.closing:
                raise RuntimeError("Science command service is closing.")
            if self.pool is not None:
                return
            import ray
            from harbor.models.task.config import EnvironmentConfig, NetworkPolicy
            from harbor.models.trial.paths import TrialPaths
            from psrl.workers.env_service.client import EnvServiceClient
            from psrl.workers.env_service.command_tool_pool import CommandToolPool
            from psrl.workers.env_service.environment_pool import EnvironmentPool, ManagedEnvironmentSlot
            from psrl.workers.env_service.overlay import (
                build_lease_overlay,
                read_kernel_driver_version,
                resolve_driver_libs,
            )
            from psrl.workers.env_service.types import EnvDemand
            from psrl.workers.env_worker.harbor import EnvWorkerEnvironment

            settings = self.settings
            actors = ray.util.list_named_actors(all_namespaces=True)
            entry = next(item for item in actors if item["name"] == settings["router_name"])
            router = ray.get_actor(entry["name"], namespace=entry["namespace"])
            client = EnvServiceClient(router, settings["node_ip"], router_name=settings["router_name"])
            demand = EnvDemand(2, settings["container_memory_mb"], True, settings["env_gpu_memory_mb"])
            driver = resolve_driver_libs(read_kernel_driver_version())

            def build(key, lease):
                overlay = build_lease_overlay(lease, driver, extra_labels=[f"external.psrl.study={settings['tag']}"])
                main = overlay["services"]["main"]
                mounts = [
                    (settings["source"], "/study", "ro"),
                    (settings["data"], "/benchmark", "ro"),
                    (str(Path(settings["output"]) / "episodes"), "/artifact", "rw"),
                    (settings["bootstrap"], "/bootstrap", "ro"),
                ]
                if settings.get("local_tf"):
                    stage = json.loads((Path(settings["output"]) / "tf-stage.json").read_text())
                    mounts.append((stage["directory"], "/opt/psrl-dependency", "ro"))
                    main["environment"].append("PSRL_LOCAL_TF=1")
                python = Path(settings["python"])
                provider = EnvWorkerEnvironment
                if settings.get("cpu_import_parent"):
                    main["environment"] += [
                        "JE_ARROW_MALLOC_CONF=background_thread:false",
                        "PSRL_BERT_MODE=" + settings.get("bert_mode", "off"),
                    ]
                    language = settings.get("base_language_import", False)
                    from dataclasses import replace

                    class ImportEnvironment(EnvWorkerEnvironment):
                        def _spec(self):
                            return replace(super()._spec(),startup_timeout_s=120,initial_process=(
                                str(python),"-u","/study/science_import_parent.py",
                                "serve","language" if language else "vision"))

                    provider = ImportEnvironment
                for prefix in dict.fromkeys((python.parent.parent, python.resolve().parent.parent)):
                    mounts.append((str(prefix), str(prefix), "ro"))
                main["volumes"] += [f"{host}:{target}:{mode}" for host, target, mode in mounts]
                main["environment"] += [
                    f"PATH={python.parent}:/usr/bin:/bin",
                    "PYTHONPATH=/bootstrap",
                    "HF_HUB_OFFLINE=1",
                    "OMP_NUM_THREADS=2",
                    "MKL_NUM_THREADS=2",
                    "OPENBLAS_NUM_THREADS=1",
                    "CUBLAS_WORKSPACE_CONFIG=:4096:8",
                ]
                folder = Path(settings["output"]) / "pool-containers" / key
                folder.mkdir(parents=True)
                self.events.append({"event": "create", "at": time.time(), "slot": key, "unit": lease.unit_id})
                return provider(
                    environment_dir=folder,
                    environment_name=key,
                    session_id=key,
                    trial_paths=TrialPaths(folder / "trial"),
                    actor_id=settings["tag"],
                    task_env_config=EnvironmentConfig(
                        docker_image=settings["image"], cpus=2, memory_mb=settings["container_memory_mb"]
                    ),
                    network_policy=NetworkPolicy(network_mode="no-network"),
                    lease_overlay=overlay,
                    gpu_execution={
                        "mode": "command",
                        "router_name": settings["router_name"],
                        "lease_id": lease.lease_id,
                    },
                )

            async def reset(environment):
                await controlled_reset(environment, settings["python"],import_parent=settings.get("cpu_import_parent",False))

            def factory(key):
                return ManagedEnvironmentSlot(
                    key, client=client, demand=demand, build_environment=build, reset_task=reset
                )

            binding = settings.get("env_binding", "default")
            if binding != "default" and settings.get("resource_policy") != "env_full":
                raise ValueError("Env-specific pool scheduling requires the full Env arm.")
            self.pool = EnvironmentPool(
                factory,
                max_size=settings["pool_slots"],
                warm_size=settings.get("warm_size", 0),
                operation_timeout_s=90,
                late_bind=settings.get("late_bind", False) or binding == "late",
                first_ready=binding == "first_ready",
            )
            self.executor = CommandToolPool(self.pool)
            if settings.get("reservation") == "episode":
                from science_episode_pool import EpisodePooledOwners

                self.executor = EpisodePooledOwners(self.pool, reset, self.events)

    async def warm(self):
        started = time.time()
        try:
            if self.settings.get("reservation") == "episode":
                raise ValueError("CPU container warmup requires command reservations.")
            await self._setup()
            await self.pool.warm(timeout_s=180)
            self.events.append({"event": "warm_ready", "started_at": started, "at": time.time(),
                                "count": self.settings.get("warm_size", 0)})
        except Exception as error:
            self.warm_error = repr(error)
            self.events.append({"event": "warm_failed", "at": time.time(), "error": self.warm_error})
        finally:
            self._save()

    async def run(self, task, mode):
        if uuid.UUID(hex=task["id"]).hex != task["id"] or mode not in ("train", "verify"):
            raise ValueError("Invalid Science task or action.")
        supported = ("imageClassificationCifar10", "imageCaptioningCOCO",
                     "languageModelingFineWeb", "naturalLanguageInferenceMNLI")
        if task["benchmark"] not in supported or task["benchmark"] not in self.settings["benchmarks"]:
            raise ValueError("Unsupported Science benchmark.")
        if not 1 <= task["epochs"] <= 1024 or task["learning_rate"] not in (0.0003, 0.001, 0.003):
            raise ValueError("Invalid Science tool arguments.")
        await self._setup()
        settings = self.settings
        requested = time.time()
        folder = Path(settings["output"]) / "episodes" / task["id"]
        folder.mkdir(parents=True, exist_ok=True)

        async def operation(owner):
            environment = owner.environment
            entered = time.time()
            if mode == "verify":
                check_artifact(folder, task, settings)
            marker = (
                "import pathlib; p=pathlib.Path('/tmp/psrl-pool-task'); assert not p.exists(); "
                f"p.write_text({task['id']!r})"
            )
            result = await environment.exec(shlex.join([settings["python"], "-I", "-S", "-c", marker]), timeout_sec=10)
            if result.return_code:
                raise RuntimeError("Science container retained another task state.")
            container = await environment._gpu_container_id()
            if settings.get("cpu_prepare", False):
                result = await environment.exec_gpu_prepared(
                    "/study/partition_prepared_worker.py",
                    {"mode": mode, "epochs": task["epochs"], "learning_rate": task["learning_rate"],
                     "checkpoint": f"/artifact/{task['id']}/artifact/model.pt",
                     "task_root": f"/benchmark/{task['benchmark']}"},
                    python=settings["python"], prepare_timeout_sec=180, timeout_sec=285,
                    wait_timeout_sec=settings["gpu_wait_timeout_s"],
                )
            else:
                argv = command(settings, task, mode)
                if settings.get("cpu_import_parent"):
                    argv[1] = "/study/science_import_parent.py"
                result = await environment.exec_gpu(
                    shlex.join(argv),
                    timeout_sec=285,
                    wait_timeout_sec=settings["gpu_wait_timeout_s"],
                    overlap_return=False,
                )
            (folder / f"{mode}.stdout").write_text(result.stdout or "")
            (folder / f"{mode}.stderr").write_text(result.stderr or "")
            if result.return_code:
                raise RuntimeError(f"Science command exited with status {result.return_code!r}.")
            value = read_result(result.stdout)
            seal_or_check_artifact(folder, task, settings, mode)
            from science_episode_owners import command_admission

            admission = command_admission(environment.last_gpu_command, owner.handle.lease)
            if settings.get("reservation", "command") == "command" and not admission.get("capacity_released"):
                raise RuntimeError("Science command retained its GPU budget.")
            admission.setdefault("unit_id", owner.handle.lease.unit_id)
            reply = {
                "result": value,
                "admission": admission,
                "container": container,
                "pool_requested_at": requested,
                "pool_entered_at": entered,
                "finished_at": time.time(),
            }
            self.events.append({"event": "command", "task": task["id"], "mode": mode, **reply})
            return reply

        try:
            return await self.executor.run(
                task["id"],
                operation,
                wait_timeout_s=settings["gpu_wait_timeout_s"],
                execution_timeout_s=settings["gpu_wait_timeout_s"] + 300,
            )
        finally:
            self._save()

    def _save(self):
        path = Path(self.settings["output"]) / "pool-events.json"
        path.write_text(
            json.dumps({"events": self.events, "pool": self.pool.snapshot() if self.pool else {}}, indent=2)
        )

    async def close(self):
        self.closing = True
        if self.settings.get("reservation") == "episode" and self.executor:
            await self.executor.close()
        if self.pool:
            await self.pool.close(timeout_s=60)
        self._save()
        return {"closed": True, "events": len(self.events)}

    async def finish(self, task_id):
        if self.settings.get("reservation") == "episode" and self.executor:
            await self.executor.finish(task_id)
        self.events.append({"event": "trajectory_finished", "task": task_id, "at": time.time()})
        self._save()
