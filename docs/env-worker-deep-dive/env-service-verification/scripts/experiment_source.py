"""Freeze current project code and record differences from an earlier experiment."""

import difflib
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

SOURCE_ROOTS = ("psrl", "examples/mlgym_bench")


def manifest(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def freeze_current(repo, runtime, output):
    """Replace inherited application code and retain explicit harness and dependency inputs."""
    before = {}
    patch = []
    for name in SOURCE_ROOTS:
        source, target = repo / name, runtime / name
        if not source.is_dir():
            raise FileNotFoundError(source)
        old = {str(p.relative_to(target)): p.read_bytes() for p in target.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        before.update({f"{name}/{key}": hashlib.sha256(value).hexdigest() for key, value in old.items()})
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        current = {str(p.relative_to(target)): p.read_bytes() for p in target.rglob("*") if p.is_file()}
        for key in sorted(old.keys() | current.keys()):
            left, right = old.get(key, b""), current.get(key, b"")
            if left != right:
                patch.extend(difflib.unified_diff(
                    left.decode("utf-8", errors="replace").splitlines(True),
                    right.decode("utf-8", errors="replace").splitlines(True),
                    fromfile=f"reference/{name}/{key}", tofile=f"current/{name}/{key}",
                ))
    current = {f"{name}/{key}": value for name in SOURCE_ROOTS
               for key, value in manifest(runtime / name).items()}
    changes = {kind: sorted(keys) for kind, keys in {
        "added": current.keys() - before.keys(),
        "removed": before.keys() - current.keys(),
        "modified": {key for key in before.keys() & current.keys() if before[key] != current[key]},
    }.items()}
    record = {
        "repo": str(repo),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "working_tree": subprocess.check_output(
            ["git", "status", "--porcelain", "--", *SOURCE_ROOTS], cwd=repo, text=True,
        ),
        "source_roots": SOURCE_ROOTS,
        "input_manifest": current,
        "changes_from_reference": changes,
        "inherited": ["Experiment harness", "Isolated dependency copies"],
    }
    (output / "source-input-audit.json").write_text(json.dumps(record, indent=2) + "\n")
    (output / "source-input.diff").write_text("".join(patch))
    print("Current source changes relative to the reference: " + json.dumps(changes))
    return record


def record_drift(audit_path, destination):
    """Report edits made since preparation while keeping a paired batch consistent."""
    audit = json.loads(audit_path.read_text())
    repo = Path(audit["repo"])
    current = {f"{name}/{key}": value for name in audit["source_roots"]
               for key, value in manifest(repo / name).items()}
    expected = audit["input_manifest"]
    changed = sorted(key for key in current.keys() | expected.keys() if current.get(key) != expected.get(key))
    destination.write_text(json.dumps({"changed_since_preparation": changed}, indent=2) + "\n")
    if changed:
        print("Working tree changed after batch preparation. Frozen batch retained: " + json.dumps(changed), flush=True)
