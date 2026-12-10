"""Verify owned container absence even when another owned worker deletes concurrently."""

import subprocess
import signal
import time


def restore_cleanup_signal():
    """Install after Ray initialization so termination executes the owner's finally block."""
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)


def cleanup_owned(tag, timeout_s=30):
    if timeout_s <= 0:
        raise ValueError("Container cleanup requires a positive time budget.")
    attempts = []
    deadline = time.monotonic() + timeout_s

    def remaining():
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError("Owned containers remain after bounded cleanup.")
        return budget

    try:
        while True:
            identifiers = set()
            for label in ("external.rlinf.study", "external.psrl.study"):
                probe = subprocess.run(
                    ["docker", "ps", "-aq", "--filter", f"label={label}={tag}"],
                    check=True, capture_output=True, text=True, timeout=min(5, remaining()),
                )
                identifiers.update(probe.stdout.split())
            if not identifiers:
                return {"complete": True, "attempts": attempts}
            if len(attempts) < 3:
                removal = subprocess.run(
                    ["docker", "rm", "-f", *sorted(identifiers)],
                    capture_output=True, text=True, timeout=min(10, remaining()),
                )
                attempts.append({"ids": sorted(identifiers), "exit_code": removal.returncode,
                                 "stderr": removal.stderr})
            time.sleep(min(0.5, remaining()))
    except (OSError, subprocess.SubprocessError) as error:
        return {"complete": False, "attempts": attempts, "error": repr(error)}
