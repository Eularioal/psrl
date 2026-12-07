"""Probe vLLM allocator sleep with NIXL registrations using small synthetic tensors."""

import argparse
import json
import os
import time
from pathlib import Path


def run(args):
    import torch
    from nixl._api import nixl_agent, nixl_agent_config
    from vllm.device_allocator.cumem import CuMemAllocator

    stream = args.output.open("w", buffering=1)

    def event(stage, **values):
        stream.write(json.dumps(dict(at=time.time(), stage=stage, **values)) + "\n")

    original_empty = torch.empty

    def traced_empty(*shape, **kwargs):
        pinned = kwargs.get("pin_memory", False)
        if pinned:
            event("pinned_allocate", shape=list(shape), device=str(kwargs.get("device")))
        try:
            return original_empty(*shape, **kwargs)
        except Exception as exc:
            event("allocation_error", error=repr(exc))
            raise

    torch.cuda.set_device(0)
    allocator = CuMemAllocator.get_instance()
    agent = nixl_agent(f"sleep-probe-{os.getpid()}", nixl_agent_config(True, False))
    tensors = []
    # One context owns both allocations. Re-entering the same tag replaces
    # vLLM's strong pool reference and can destroy a still-live PyTorch pool.
    with allocator.use_memory_pool("weights"):
        for size in (64, 256):
            tensor = torch.full((size * 1024**2,), 7, dtype=torch.uint8, device="cuda")
            tensors.append(tensor)
    torch.cuda.synchronize()
    torch.empty = traced_empty
    try:
        for cycle in range(2):
            registration = agent.register_memory(tensors)
            event("registered", cycle=cycle, order=args.order,
                  allocations=[dict(bytes=v.handle[1], tag=v.tag) for v in allocator.pointer_to_data.values()])
            if args.order == "before":
                agent.deregister_memory(registration)
                event("deregistered_before_sleep", cycle=cycle)
            allocator.sleep(offload_tags=("weights",))
            event("slept", cycle=cycle)
            if args.order == "after":
                agent.deregister_memory(registration)
                event("deregistered_after_sleep", cycle=cycle)
            allocator.wake_up()
            torch.cuda.synchronize()
            assert all(t[0].item() == 7 and t[-1].item() == 7 for t in tensors), "Restored bytes differ."
            event("restored", cycle=cycle)
        event("complete", scope="Allocator and NIXL registration only. No inference or parameter service.")
    except Exception as exc:
        event("failed", error=repr(exc))
        raise
    finally:
        torch.empty = original_empty
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=("before", "after"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
