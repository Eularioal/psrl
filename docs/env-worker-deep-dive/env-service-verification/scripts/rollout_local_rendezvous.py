"""Give each single-node generation executor its own process-group rendezvous file."""

import tempfile
from pathlib import Path


def create_local_rendezvous():
    """Keep the directory alive on the executor until its worker processes have exited."""
    directory = tempfile.TemporaryDirectory(prefix="psrl-rdv-")
    return directory, (Path(directory.name) / "store").as_uri()
