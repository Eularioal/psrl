"""Copy a trusted installation from a read-only prefix into a new private node-local scratch directory."""

import base64
import csv
import hashlib
import importlib.metadata
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def stage(root):
    start = time.monotonic()
    dist = importlib.metadata.distribution("transformers")
    record = dist.read_text("RECORD")
    entries = {}
    for name, digest, size in csv.reader(record.splitlines()):
        if not name.startswith("transformers/") or "__pycache__" in name.split("/"):
            continue
        if ".." in Path(name).parts or not digest.startswith("sha256=") or name in entries:
            raise ValueError(name)
        entries[name] = (digest, int(size))
    if "transformers/__init__.py" not in entries:
        raise ValueError("Missing package source")
    root.mkdir(mode=0o700, exist_ok=False)

    def copy(name):
        source = dist.locate_file(name)
        content = source.read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        if ("sha256=" + digest, len(content)) != entries[name]:
            raise ValueError(f"Source differs from installed RECORD: {name}")
        dst = root / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_bytes(content)
        if dst.read_bytes() != content:
            raise OSError(name)

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(copy, entries))
    return dict(
        version=dist.version,
        files=len(entries),
        size=sum(s for _, s in entries.values()),
        manifest=hashlib.sha256(record.encode()).hexdigest(),
        seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    print(json.dumps(stage(Path(sys.argv[1]))))
