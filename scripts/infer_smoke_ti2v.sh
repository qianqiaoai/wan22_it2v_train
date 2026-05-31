#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-/mnt/data/nlp/user/qiaoqian/models/Wan2.2-TI2V-5B}"
PROMPT_FILE="${PROMPT_FILE:-${PROJECT_DIR}/inference_data/prompt.txt}"
REF_DIR="${REF_DIR:-${PROJECT_DIR}/inference_data/ref}"
REF_GLOB="${REF_GLOB:-ref_01.png}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/wan22_it2v_infer_smoke_official}"
MANIFEST_PATH="${MANIFEST_PATH:-${OUTPUT_DIR}/manifest.jsonl}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

cd "${PROJECT_DIR}"

python scripts/batch_infer_wan_i2v.py \
  --task ti2v-5B \
  --ckpt_dir "${CKPT_DIR}" \
  --prompt_file "${PROMPT_FILE}" \
  --ref_dir "${REF_DIR}" \
  --ref_glob "${REF_GLOB}" \
  --output_dir "${OUTPUT_DIR}" \
  --manifest_path "${MANIFEST_PATH}" \
  --size "704*1280" \
  --frame_num "${FRAME_NUM:-5}" \
  --sample_steps "${SAMPLE_STEPS:-1}" \
  --max_jobs "${MAX_JOBS:-1}" \
  --base_seed "${BASE_SEED:-1234}" \
  --same_seed \
  --offload_model True \
  --convert_model_dtype \
  --t5_cpu \
  --stop_on_error \
  --log_level "${LOG_LEVEL:-INFO}"
