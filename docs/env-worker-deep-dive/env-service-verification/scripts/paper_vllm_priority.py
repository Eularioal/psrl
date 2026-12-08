"""Apply DynaRL Algorithm 2 inside the pinned vLLM V1 waiting queue."""

import json
import os
import time
from collections import deque

from vllm.v1.core.kv_cache_utils import hash_request_tokens
from vllm.v1.core.sched.scheduler import Scheduler


def matched_prefix_tokens(manager, request):
    if not manager.enable_caching or request.sampling_params.prompt_logprobs is not None:
        return 0
    hashes = manager.req_to_block_hashes.get(request.request_id)
    if not hashes:
        hashes = hash_request_tokens(manager.caching_hash_fn, manager.block_size, request)
    if len(hashes) * manager.block_size == request.num_tokens:
        hashes = hashes[:-1]
    blocks = manager.specialized_manager.find_longest_cache_hit(hashes)
    count = len(blocks) - int(manager.use_eagle and bool(blocks))
    return count * manager.block_size


class DynaRLScheduler(Scheduler):
    """Order actual engine admission by tool progress and current cached prefix."""

    def schedule(self):
        if self.waiting:
            rows = []
            for index, request in enumerate(self.waiting):
                parts = request.request_id.split("/", 2)
                if len(parts) != 3 or parts[0] != "dynarl" or not parts[1].isdigit():
                    raise ValueError("DynaRL engine requests require explicit completed tool counts.")
                completed = int(parts[1])
                matched = matched_prefix_tokens(self.kv_cache_manager, request)
                rows.append((completed, matched, index, request))
            rows.sort(key=lambda row: (-row[0], -row[1], row[2]))
            self.waiting = deque(row[3] for row in rows)
            trace = os.environ.get("DYNA_RL_PRIORITY_TRACE")
            if trace:
                row = dict(
                    at=time.time(),
                    pid=os.getpid(),
                    event="engine_queue_order",
                    requests=[
                        dict(id=request.request_id, completed_tools=completed, matched_tokens=matched)
                        for completed, matched, _, request in rows
                    ],
                )
                # A per process file avoids interleaving engine trace records.
                with open(f"{trace}.{os.getpid()}.jsonl", "a") as stream:
                    stream.write(json.dumps(row) + "\n")
        return super().schedule()
