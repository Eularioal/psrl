#!/usr/bin/env bash
set -uo pipefail
source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUDA_HOME=/usr/local/cuda CPATH=/tmp/psrl-native-baselines-20261204/cpython311/Include
export CUDA_VISIBLE_DEVICES=GPU-0cf07dbb-f390-b5fa-a73d-55220ef7390d
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/source"
exec 9>/tmp/psrl-vision-startup-optimized-20261130.lock
flock -n 9 || exit 75
nvidia-smi --query-compute-apps=pid --format=csv,noheader > "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/preflight-processes.txt"
if test -s "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/preflight-processes.txt"; then exit 76; fi
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/preflight-gpus.txt"
timeout -k 30 420 /tmp/psrl-native-baselines-20261204/native311/bin/python -u "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/source/probe_paper_priority.py" --gpu-uuid GPU-0cf07dbb-f390-b5fa-a73d-55220ef7390d --model /apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/rlinf-original-dynamic-20261207/model --output "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/priority"
probe_exit=$?
echo "$probe_exit" > "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/exit-code.txt"
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader > "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/release-processes.txt"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > "/apdcephfs_zwfy10_303541817/share_303541817/lw/psrl/docs/env-worker-deep-dive/env-service-verification/results/paper-scheduling-20261208-r2/release-gpus.txt"
exit "$probe_exit"
