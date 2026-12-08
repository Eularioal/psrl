"""Verify owned container absence even when another owned worker deletes concurrently."""

import subprocess
import signal


def restore_cleanup_signal():
    """Install after Ray initialization so termination executes the owner's finally block."""
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)


def cleanup_owned(tag):
    attempts = []
    try:
        for _ in range(3):
            identifiers = set()
            for label in ("external.rlinf.study", "external.psrl.study"):
                probe = subprocess.run(
                    ["docker", "ps", "-aq", "--filter", f"label={label}={tag}"],
                    check=True, capture_output=True, text=True, timeout=10,
                )
                identifiers.update(probe.stdout.split())
            if not identifiers:
                return {"complete": True, "attempts": attempts}
            removal = subprocess.run(
                ["docker", "rm", "-f", *sorted(identifiers)],
                capture_output=True, text=True, timeout=30,
            )
            attempts.append({"ids": sorted(identifiers), "exit_code": removal.returncode,
                             "stderr": removal.stderr})
        return {"complete": False, "attempts": attempts, "error": "Owned containers remain after bounded cleanup."}
    except (OSError, subprocess.SubprocessError) as error:
        return {"complete": False, "attempts": attempts, "error": repr(error)}
