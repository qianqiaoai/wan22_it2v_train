#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/wan22_it2v_5b.yaml}"

MASTER_ADDR="${MASTER_ADDR:-172.16.208.20}"
MASTER_PORT="${MASTER_PORT:-12353}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
SSH_PORT="${SSH_PORT:-53022}"
CONDA_INIT="${CONDA_INIT:-/home/zzzhong/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-ovi}"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Space separated hosts, for example:
# export SLAVE_ADDRS="172.16.208.24 172.16.208.22 172.16.208.31"
SLAVE_ADDRS="${SLAVE_ADDRS:-}"
read -r -a SLAVE_ARRAY <<< "${SLAVE_ADDRS}"
NNODES="$(( ${#SLAVE_ARRAY[@]} + 1 ))"

declare -a PIDS=()

cleanup() {
  echo "Stopping distributed training..."
  for pid in "${PIDS[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done

  for slave_addr in "${SLAVE_ARRAY[@]}"; do
    ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no -o ConnectTimeout=10 "${slave_addr}" \
      "pkill -TERM -f 'wan_it2v_train.train' || true; pkill -TERM -f 'torchrun' || true" || true
  done
}
trap cleanup SIGINT SIGTERM

shell_quote() {
  printf "%q" "$1"
}

build_node_cmd() {
  local node_rank="$1"
  cat <<EOF
source $(shell_quote "${CONDA_INIT}") && \
conda activate $(shell_quote "${CONDA_ENV}") && \
export PYTHONWARNINGS=ignore::FutureWarning && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
export TRITON_CACHE_DIR=/tmp/triton_cache && \
export OMP_NUM_THREADS=8 && \
export NCCL_IB_TIMEOUT=50 && \
export TORCH_NCCL_BLOCKING_WAIT=1 && \
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 && \
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} && \
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-NET,INIT} && \
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0} && \
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-bond0.3306} && \
export NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION:-4} && \
export NCCL_IB_RETRY_CNT=${NCCL_IB_RETRY_CNT:-7} && \
export NCCL_IB_HCA=${NCCL_IB_HCA:-^mlx5_bond_0,mlx5_bond_1} && \
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0} && \
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-bond0.3306} && \
export GLOO_SOCKET_TIMEOUT=${GLOO_SOCKET_TIMEOUT:-3600} && \
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} && \
cd $(shell_quote "${PROJECT_DIR}") && \
export PYTHONPATH=$(shell_quote "${PROJECT_DIR}/src"):\${PYTHONPATH:-} && \
torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${node_rank}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    -m wan_it2v_train.train \
    --config $(shell_quote "${CONFIG_PATH}")
EOF
}

echo "Starting master ${MASTER_ADDR} rank 0/${NNODES}"
bash -lc "$(build_node_cmd 0)" &
PIDS+=("$!")

for i in "${!SLAVE_ARRAY[@]}"; do
  node_rank="$((i + 1))"
  slave_addr="${SLAVE_ARRAY[$i]}"
  echo "Starting slave ${slave_addr} rank ${node_rank}/${NNODES}"
  remote_cmd="$(build_node_cmd "${node_rank}")"
  ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no "${slave_addr}" \
    "bash -lc $(shell_quote "${remote_cmd}")" &
  PIDS+=("$!")
done

wait
