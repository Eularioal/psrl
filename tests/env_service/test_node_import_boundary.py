"""Keep node bookkeeping independent of model and tensor dependencies."""

import os
import subprocess
import sys


def test_node_and_docker_import_without_torch_or_inference():
    script = '''
import importlib.abc
import sys

class BlockModelDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("torch", "vllm"):
            raise AssertionError("Node bookkeeping imported model dependencies.")

sys.meta_path.insert(0, BlockModelDependencies())
from psrl.workers.env_service.node import EnvNodeService
from psrl.utils.common.docker_utils import CLEANUP_EXECUTOR
from psrl.utils.common import http_utils
from psrl.utils.common.utils import b64_dumps, b64_loads
assert b64_loads(b64_dumps({"node": "test"})) == {"node": "test"}
assert EnvNodeService is not None and CLEANUP_EXECUTOR is not None
assert callable(http_utils.find_available_port)
assert "torch" not in sys.modules and "vllm" not in sys.modules
'''
    subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1"),
        check=True,
        timeout=30,
    )
