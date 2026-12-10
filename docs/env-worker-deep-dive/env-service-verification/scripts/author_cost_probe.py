"""Collect author worker timers without changing scheduling or model execution."""

import functools
import json
import time
from pathlib import Path


def record(worker, method, before, elapsed):
    config = worker.cfg if method in ("run_training", "run_inference") else worker._cfg
    if not config.science.get("author_profile", False):
        return
    folder = Path(config.science.output) / "author-costs"
    folder.mkdir(exist_ok=True)
    after = dict(getattr(worker, "_timer_metrics", {}))
    row = {"at": time.time(), "method": method, "rank": worker._rank,
           "elapsed_including_wait_s": elapsed,
           "author_timer_delta_s": {key: value - before.get(key, 0) for key, value in after.items()}}
    with (folder / f"{method}-{worker._rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def instrument_actor(cls):
    """Preserve the original actor class and record its own per-stage timers."""
    for method in ("run_training", "run_inference"):
        original = getattr(cls, method)

        def wrap(function, name):
            @functools.wraps(function)
            def measured(self, *args, **kwargs):
                before = dict(getattr(self, "_timer_metrics", {}))
                started = time.monotonic()
                result = function(self, *args, **kwargs)
                record(self, name, before, time.monotonic() - started)
                return result

            return measured

        setattr(cls, method, wrap(original, method))
    return cls
