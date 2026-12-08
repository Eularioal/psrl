#!/usr/bin/env bash
set -euo pipefail
source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null
export PSRL_WORKSPACE=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CPATH=/tmp/psrl-native-baselines-20261204/cpython311/Include
export TRITON_CACHE_DIR=/tmp/psrl-native-baselines-20261204/triton-cache
export CUDA_HOME=/usr/local/cuda DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock
export PSRL_RLINF_NODE_GPU_BUDGET=4
export RLINF_CODE_WORKING_DIR=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-runnable-gpu-20261208-r1/g48-10/source/rlinf-author/rlinf
export PYTHONPATH=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-runnable-gpu-20261208-r1/g48-10/source/rlinf-author:/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-runnable-gpu-20261208-r1/g48-10/source:/tmp/psrl-native-baselines-20261204/megatron:/tmp/psrl-native-baselines-20261204/reshard
unset DOCKER_CONTEXT RAY_ADDRESS DYNA_RL_PRIORITY_TRACE
cd /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-runnable-gpu-20261208-r1/g48-10
exec /tmp/psrl-native-baselines-20261204/native311/bin/python -u /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-runnable-gpu-20261208-r1/g48-10/source/run_rlinf_science_dynamic.py --root /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-runnable-gpu-20261208-r1/g48-10 --arms rlinf_dynamic rlinf_priority command_static env_full episode_static
