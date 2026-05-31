#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 0 ]]; then
  CONFIG_PATH="$1"
  shift
else
  CONFIG_PATH="configs/wan22_it2v_5b.yaml"
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29541}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/wan22_it2v_train_smoke}"

export CUDA_VISIBLE_DEVICES
export PYTHONWARNINGS="ignore::FutureWarning"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/wan22_it2v_pycache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-15}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-ERROR}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

torchrun \
  --master_port "${MASTER_PORT}" \
  --nproc_per_node "${NPROC_PER_NODE}" \
  -m wan_it2v_train.train \
  --config "${CONFIG_PATH}" \
  --set data.max_num_frames=5 \
  --set data.dataloader_num_workers=0 \
  --set training.max_steps=1 \
  --set training.max_epochs=1 \
  --set training.save_steps=0 \
  --set training.save_final=false \
  --set training.save_epoch_end=false \
  --set training.log_steps=1 \
  --set training.output_dir="${OUTPUT_DIR}" \
  --set distributed.fsdp=false \
  "$@"
