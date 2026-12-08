#!/usr/bin/env bash
set -uo pipefail
source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null
export PSRL_WORKSPACE=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CPATH=/tmp/psrl-native-baselines-20261204/cpython311/Include
export CUDA_HOME=/usr/local/cuda DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock
export PSRL_RLINF_NODE_GPU_BUDGET=8
unset DOCKER_CONTEXT RAY_ADDRESS
export RLINF_CODE_WORKING_DIR=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-tool-migration-20261208-r2/source/rlinf-author/rlinf
export PYTHONPATH=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-tool-migration-20261208-r2/source/rlinf-author:/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-tool-migration-20261208-r2/source:/tmp/psrl-native-baselines-20261204/megatron:/tmp/psrl-native-baselines-20261204/reshard
cd /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-tool-migration-20261208-r2
exec 9>/tmp/psrl-vision-startup-optimized-20261130.lock
flock -n 9 || exit 75
/tmp/psrl-native-baselines-20261204/native311/bin/python -c 'from pathlib import Path; from run_rlinf_science_dynamic import queue_preflight; queue_preflight(Path("."))' || exit 76
/tmp/psrl-native-baselines-20261204/native311/bin/python poll-runtime.py prepare || exit 77
timeout -k 30 400 /tmp/psrl-native-baselines-20261204/native311/bin/python -u source/probe_paper_tool_migration.py --settings probe/settings.json
probe_exit=$?
echo "$probe_exit" > probe/exit-code.txt
/tmp/psrl-native-baselines-20261204/native311/bin/python poll-runtime.py cleanup
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader > probe/release-processes.txt
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > probe/release-gpus.txt
exit "$probe_exit"
