"""Verify a real partial generation moves between GPUs before the bounded integration workload."""

import asyncio
import hashlib
import json
import time


async def verify_migration(service):
    """Use actual vLLM requests, retain their prefix, and physically release the source GPU."""
    source, destination = 0, 2
    tokens, budget = [42] * 128, 256
    started = time.time()
    await service.transition(destination, "restore")
    pending = asyncio.create_task(
        service.engine(
            source,
            "generate",
            ids=tokens,
            remaining=budget,
            expected_version=service.version,
            completed_tools=0,
            migration_enabled=True,
            probe_min_tokens=True,
        )
    )
    try:
        async with asyncio.timeout(60):
            while True:
                status = await service.engine(source, "status")
                if any(r["generated_tokens"] >= 4 for r in status["requests"]):
                    break
                if pending.done():
                    raise RuntimeError("Migration probe finished before an in-flight request was observed.")
                await asyncio.sleep(0.01)
            await service.role(source, "draining_shared")
            migration = await service.engine(source, "migrate")
            partial = await pending
            if not partial["migrated"] or not 0 < len(partial["tokens"]) < budget or partial["finished"]:
                raise RuntimeError("The engine did not preserve a nonempty unfinished generation.")
            await service.transition(source, "borrow")
            continuation = tokens + partial["tokens"]
            resumed = await service.engine(
                destination,
                "generate",
                ids=continuation,
                remaining=budget - len(partial["tokens"]),
                expected_version=service.version,
                completed_tools=0,
                migration_enabled=True,
                probe_min_tokens=True,
            )
            expected_hash = hashlib.sha256(json.dumps(continuation).encode()).hexdigest()
            if (
                resumed["input_sha256"] != expected_hash
                or partial["version"] != resumed["version"]
                or len(partial["tokens"]) + len(resumed["tokens"]) != budget
                or not resumed["finished"]
            ):
                raise RuntimeError("Cross-device continuation lost its prefix, version, or token budget.")
            service.events.append(
                dict(
                    at=time.time(),
                    migration_probe=dict(
                        accepted=True,
                        started_at=started,
                        source_gpu=service.gpu(source),
                        destination_gpu=service.gpu(destination),
                        partial_tokens=len(partial["tokens"]),
                        continuation_tokens=len(resumed["tokens"]),
                        logical_token_budget=budget,
                        input_sha256=expected_hash,
                        model_version=service.version,
                        source_physically_released=True,
                        migration=migration,
                        extra_engine_requests=2,
                    ),
                )
            )
            await service.apply_allocation(service.topology.initial, "migration_probe_restore")
            service.save()
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
