"""Reproduce TCP port reuse and verify isolated real CPU process groups."""

import multiprocessing
import os
import socket
import sys
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from rollout_local_rendezvous import create_local_rendezvous  # noqa: E402


def collective_worker(uri, rank, group, output):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        value = torch.tensor(group * 100 + rank + 1)
        dist.all_reduce(value)
        output.put((group, rank, value.item()))
    finally:
        dist.destroy_process_group()


def test_six_executors_have_unique_nonexistent_store_files():
    resources = [create_local_rendezvous() for _ in range(6)]
    paths = [Path(urlparse(uri).path) for _, uri in resources]
    try:
        assert len(set(paths)) == 6
        assert all(path.parent.is_dir() and not path.exists() for path in paths)
        assert all(path.parent.stat().st_mode & 0o077 == 0 for path in paths)
    finally:
        for directory, _ in resources:
            directory.cleanup()
    assert all(not path.parent.exists() for path in paths)


def test_file_groups_complete_while_old_selected_tcp_port_is_occupied():
    import torch.distributed as dist

    resources = [create_local_rendezvous() for _ in range(2)]
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    processes = []
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    try:
        with socket.socket() as competing:
            competing.bind(("127.0.0.1", port))
            competing.listen()
            with pytest.raises(RuntimeError, match="EADDRINUSE|address already in use"):
                dist.TCPStore("127.0.0.1", port, 1, True, timeout=timedelta(seconds=2))
            for group, (_, uri) in enumerate(resources):
                for rank in range(2):
                    process = context.Process(target=collective_worker, args=(uri, rank, group, output))
                    processes.append(process)
                    process.start()
            observed = sorted(output.get(timeout=60) for _ in processes)
            assert observed == [(0, 0, 3), (0, 1, 3), (1, 0, 203), (1, 1, 203)]
            for process in processes:
                process.join(timeout=10)
                assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
        output.close()
        for directory, _ in resources:
            directory.cleanup()
