"""Verify paper request ordering and real prefix matches on one vLLM GPU."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path


async def probe(args):
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    )
    matches = [row.split(",")[0].strip() for row in devices.splitlines() if row.split(",")[1].strip() == args.gpu_uuid]
    if len(matches) != 1:
        raise RuntimeError("The requested GPU UUID does not have a unique current device mapping.")
    os.environ["CUDA_VISIBLE_DEVICES"] = matches[0]
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["DYNA_RL_PRIORITY_TRACE"] = str(args.output / "priority")
    started = time.time()
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.24,
            max_model_len=1024,
            max_num_seqs=1,
            max_num_batched_tokens=1024,
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_log_stats=False,
            scheduler_cls="paper_vllm_priority.DynaRLScheduler",
        )
    )
    outputs = {}

    async def generate(identity, tokens, length):
        result = None
        async for result in engine.generate(
            {"prompt_token_ids": tokens},
            SamplingParams(temperature=0, max_tokens=length, ignore_eos=True),
            request_id=identity,
        ):
            pass
        outputs[identity] = dict(tokens=len(result.outputs[0].token_ids), finished_at=time.time())

    try:
        warm = [151644] + [1000] * 254 + [151645]
        await generate("dynarl/0/warmup", warm, 1)
        blocker = asyncio.create_task(generate("dynarl/0/blocker", [151644] + [2000] * 32, 256))
        await asyncio.sleep(0.1)
        jobs = [
            asyncio.create_task(generate(identity, tokens, 8))
            for identity, tokens in (
                ("dynarl/0/early-warm", warm),
                ("dynarl/2/late-cold", [151644] + [3000] * 254 + [151645]),
                ("dynarl/2/late-warm", warm),
            )
        ]
        await asyncio.gather(blocker, *jobs)
    finally:
        engine.shutdown()
    traces = [
        json.loads(line) for path in args.output.glob("priority.*.jsonl") for line in path.read_text().splitlines()
    ]
    matches = [
        row
        for row in traces
        if {request["id"] for request in row["requests"]}
        >= {"dynarl/0/early-warm", "dynarl/2/late-cold", "dynarl/2/late-warm"}
    ]
    if not matches:
        raise RuntimeError("The probe did not establish the required simultaneous waiting queue.")
    observed = matches[0]["requests"]
    identities = [request["id"] for request in observed]
    if identities[:3] != ["dynarl/2/late-warm", "dynarl/2/late-cold", "dynarl/0/early-warm"]:
        raise RuntimeError(f"Unexpected engine request priority {identities!r}.")
    if observed[0]["matched_tokens"] <= 0 or observed[1]["matched_tokens"] != 0:
        raise RuntimeError("The probe did not distinguish a real cache hit from a cache miss.")
    if sum(output["tokens"] for output in outputs.values()) != 281:
        raise RuntimeError("The engine completed a different generation workload.")
    record = dict(
        status="pass",
        mechanism="request_priority_and_engine_prefix_match",
        kind="real_gpu",
        started_at=started,
        finished_at=time.time(),
        outputs=outputs,
        queue=observed,
        vllm_version=importlib.metadata.version("vllm"),
        model=args.model,
        scheduler_sha256=hashlib.sha256(Path(__file__).with_name("paper_vllm_priority.py").read_bytes()).hexdigest(),
        scope="One engine, four measured requests and one warmup, zero training steps.",
    )
    (args.output / "result.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(probe(parser.parse_args()))
