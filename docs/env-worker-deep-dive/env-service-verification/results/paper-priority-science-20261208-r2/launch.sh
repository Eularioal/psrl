#!/usr/bin/env bash
set -euo pipefail
source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null
export PSRL_WORKSPACE=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CPATH=/tmp/psrl-native-baselines-20261204/cpython311/Include
export TRITON_CACHE_DIR=/tmp/psrl-native-baselines-20261204/triton-cache
export CUDA_HOME=/usr/local/cuda
export DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock
export PSRL_RLINF_NODE_GPU_BUDGET=4
export RLINF_CODE_WORKING_DIR=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2/source/rlinf-author/rlinf
export PYTHONPATH=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2/source/rlinf-author:/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2/source:/tmp/psrl-native-baselines-20261204/megatron:/tmp/psrl-native-baselines-20261204/reshard
export DYNA_RL_PRIORITY_TRACE=/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2/rlinf_dynamic/priority
unset DOCKER_CONTEXT RAY_ADDRESS
cd /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2
exec /tmp/psrl-native-baselines-20261204/native311/bin/python -u /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2/source/run_rlinf_science_dynamic.py --root /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-priority-science-20261208-r2 --arms rlinf_dynamic
