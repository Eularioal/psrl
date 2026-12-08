"""Record real Docker limits for the bounded, equal tool-capacity comparison."""

import json
import subprocess
import time


def audit_limits(containers):
    """Check configured hard limits on live containers, not observed CPU usage."""
    rows = []
    for container in containers:
        config = container["HostConfig"]
        nano = config.get("NanoCpus", 0)
        quota, period = config.get("CpuQuota", 0), config.get("CpuPeriod", 0)
        cpus = nano / 1e9 if nano else quota / (period or 100000) if quota > 0 else 0
        memory = config.get("Memory", 0)
        if not 0 < cpus <= 2 or not 0 < memory <= 8 * 1024**3:
            raise ValueError("A tool container has missing or excessive CPU/memory limits.")
        rows.append(dict(id=container["Id"], cpus=cpus, memory_bytes=memory))
    if len(rows) > 8:
        raise ValueError("The tool container count exceeds the equal eight-slot budget.")
    return rows


def sample_container_limits(tag, arm):
    """Retain transient inspection failures while rejecting observed cap violations."""
    record = dict(at=time.time())
    try:
        ids = set()
        for label in ("external.rlinf.study", "external.psrl.study"):
            result = subprocess.check_output(
                ["docker", "ps", "-q", "--filter", f"label={label}={tag}"],
                text=True,
                timeout=5,
            )
            ids.update(result.split())
        containers = []
        if ids:
            containers = json.loads(subprocess.check_output(["docker", "inspect", *sorted(ids)], text=True, timeout=5))
        record["containers"] = audit_limits(containers)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        record["missing"] = repr(error)
    except ValueError as error:
        record["violation"] = str(error)
        raise
    finally:
        with (arm / "container-limits.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
