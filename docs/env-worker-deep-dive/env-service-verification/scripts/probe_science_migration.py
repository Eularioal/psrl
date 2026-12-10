"""Compare drain and continuation using two real vLLM replicas and a CUDA vision task."""

import argparse
import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from science_env_bridge import NativeEngineBridge, rpc, unix_server
from science_migration_policy import migration_decision


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


async def engine(args):
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=args.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=.3,
        enforce_eager=True, max_num_seqs=4, enable_sleep_mode=True, enable_prefix_caching=True,
    ))
    params = SamplingParams(temperature=0, max_tokens=3072, min_tokens=3072, ignore_eos=True)
    owner = NativeEngineBridge(SimpleNamespace(
        _async_engine=model, _rank=args.engine, _sampling_params=params, _tokenizer=tokenizer,
        _cfg=SimpleNamespace(runner=SimpleNamespace(seq_length=4096),
                             science=SimpleNamespace(output=str(args.root))),
    ))
    owner.ready = owner._gpu_weights_valid = True
    owner.version = 1
    socket = f"/tmp/science-migrate-{args.root.name}-{args.engine}.sock"
    server = await unix_server(socket, owner.dispatch)
    save(args.root / f"engine-{args.engine}.json", {"socket": socket})
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    try:
        async with server:
            await stop.wait()
    finally:
        model.shutdown()
        Path(socket).unlink(missing_ok=True)


async def vision(args, arm):
    output = args.root / arm
    output.mkdir()
    command = [args.tool_python, str(args.root / "vision-worker.py"), "--mode", "train",
               "--steps", "32", "--learning-rate", "0.001", "--data-root", str(args.data / "public"),
               "--checkpoint", str(output / "model.pt")]
    result = {"started_at": time.time()}
    for mode in ("train", "verify"):
        command[command.index("--mode") + 1] = mode
        command[command.index("--data-root") + 1] = str(args.data / ("public" if mode == "train" else "private"))
        with (output / f"{mode}.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(
                *command, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(args.source / "bootstrap")),
                stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True,
            )
            try:
                async with asyncio.timeout(180):
                    code = await process.wait()
                if code:
                    raise RuntimeError(f"Vision {mode!r} exited with {code!r}.")
            finally:
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
        rows = [json.loads(line.split("=", 1)[1]) for line in (output / f"{mode}.log").read_text().splitlines()
                if line.startswith("PARTITION_RESULT=")]
        if len(rows) != 1 or rows[0]["cuda_readback"] != 528:
            raise RuntimeError("Vision CUDA validation failed.")
        result[mode] = rows[0]
    result["finished_at"] = time.time()
    return result


async def compare(args):
    from transformers import AutoTokenizer

    sockets = [json.loads((args.root / f"engine-{rank}.json").read_text())["socket"] for rank in (0, 1)]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = tokenizer.encode("Explain step by step how to train and validate an image classification model. " * 8)
    # Equalize the first decode setup before either timed arm.
    for socket in sockets:
        await rpc(socket, "generate", ids=prompt, remaining=16, expected_version=1, migration_enabled=True)
    results = []
    costs = {"minimum_progress_tokens": 64, "prefill_tokens_per_s": 1000, "fixed_s": 2,
             "destination_interference_s_per_request": 1, "minimum_saved_s": 1}
    for arm in ("drain", "migrate"):
        started = time.time()
        initial = asyncio.create_task(rpc(sockets[0], "generate", ids=prompt, remaining=3072,
                                          expected_version=1, migration_enabled=True))
        async with asyncio.timeout(60):
            while True:
                status = await rpc(sockets[0], "status")
                if status["requests"] and status["requests"][0]["generated_tokens"] >= 128:
                    break
                if initial.done():
                    raise RuntimeError("The long request ended before the migration decision.")
                await asyncio.sleep(.1)
        decision_at = time.time()
        decision = migration_decision(status, await rpc(sockets[1], "status"), costs, capacity=4)
        await rpc(sockets[0], "state", state="draining_shared")
        if arm == "migrate":
            if decision["action"] != "migrate":
                raise RuntimeError(f"Measured request did not justify migration: {decision!r}.")
            await rpc(sockets[0], "migrate")
        first = await initial
        continuation = None
        if not first["finished"]:
            if arm != "migrate" or not first["tokens"]:
                raise RuntimeError("Unexpected partial generation.")
            continuation = asyncio.create_task(rpc(
                sockets[1], "generate", ids=prompt + first["tokens"], remaining=3072 - len(first["tokens"]),
                expected_version=1, migration_enabled=True,
            ))
        await rpc(sockets[0], "state", state="retiring")
        await rpc(sockets[0], "sleep")
        released = time.time()
        tool = await vision(args, arm)
        suffix = await continuation if continuation else {"tokens": [], "version": 1, "finished": True}
        tokens = first["tokens"] + suffix["tokens"]
        if len(tokens) != 3072 or suffix["version"] != 1 or not suffix["finished"]:
            raise RuntimeError("Continuation lost tokens or the policy version.")
        await rpc(sockets[0], "state", state="restoring")
        await rpc(sockets[0], "wake")
        await rpc(sockets[0], "state", state="resident")
        row = {"arm": arm, "started_at": started, "finished_at": time.time(),
               "decision_at": decision_at, "released_at": released, "decision": decision,
               "handoffs": int(continuation is not None), "first_tokens": len(first["tokens"]),
               "tokens": tokens, "tool": tool}
        results.append(row)
        save(args.root / "partial-results.json", results)
    if results[0]["tool"]["verify"]["reward"] != results[1]["tool"]["verify"]["reward"]:
        raise RuntimeError("Vision scores differ between fixed-action arms.")
    save(args.root / "comparison.json", {"status": "complete", "arms": results,
         "same_tokens": results[0]["tokens"] == results[1]["tokens"],
         "scope": "Real two-replica generation migration plus fixed CIFAR train and verify. Zero policy steps. "
                  "Trusted host tool process after sleep. Formal Docker admission is validated "
                  "in the common training batch.",
         "timing": "Warm replicas at common entry through vision completion, generation completion and source wake."})


def main(args):
    if args.engine is not None:
        asyncio.run(engine(args))
        return
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    from run_rlinf_science_dynamic import sample, stop_process

    processes, logs = [], []
    lock_path = Path("/tmp/psrl-vision-startup-optimized-20261130.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not sample()["idle"]:
            raise RuntimeError("The node has another GPU task.")
        args.root.mkdir(exist_ok=False)
        (args.root / "vision-worker.py").write_text((args.source / "partition_worker.py").read_text().replace(
            "/study/examples/mlgym_bench/vision.py", str(args.source / "examples/mlgym_bench/vision.py")))
        save(args.root / "protocol.json", {"model": args.model, "data": str(args.data),
             "source": str(args.source), "gpu_indices": [0, 1], "requests_per_arm": 1,
             "output_tokens": 3072, "vision_commands_per_arm": 2, "policy_steps": 0,
             "max_job_s": 900, "repetitions": 1, "attempts": 1})
        try:
            for rank in (0, 1):
                log = (args.root / f"engine-{rank}.log").open("w")
                logs.append(log)
                process = subprocess.Popen(
                    [sys.executable, __file__, "--root", str(args.root), "--model", args.model,
                     "--engine", str(rank)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank)),
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                processes.append(process)
            deadline = time.monotonic() + 300
            while not all((args.root / f"engine-{rank}.json").exists() for rank in (0, 1)):
                if any(p.poll() is not None for p in processes) or time.monotonic() > deadline:
                    raise RuntimeError("Migration probe engines failed to become ready.")
                time.sleep(1)
            asyncio.run(asyncio.wait_for(compare(args), 500))
        finally:
            for process in processes:
                stop_process(process)
            for log in logs:
                log.close()
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                state = sample()
                if state["idle"]:
                    break
                time.sleep(1)
            save(args.root / "physical-release.json", state)
            if not state["idle"]:
                raise RuntimeError("Migration probe did not release physical GPU resources.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", type=int)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--tool-python")
    main(parser.parse_args())
