#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
CKPT_BASE="${CKPT_BASE:-${ROOT}/checkpoints}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${ROOT}/.cache/openpi}"
HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
OPENPI_LOCAL_LIBERO_ROOT="${OPENPI_LOCAL_LIBERO_ROOT:-${ROOT}/data/libero_mujoco3.3.2}"
PIPELINE_ID="${PIPELINE_ID:-pi05_larmoe_libero_pipeline_$(date +%Y%m%d_%H%M%S)}"

GPU_IDS="${GPU_IDS:-}"
if [[ -n "${GPU_IDS}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
fi
if [[ -z "${FSDP_DEVICES:-}" ]]; then
  if [[ -n "${GPU_IDS}" ]]; then
    FSDP_DEVICES="$(awk -F',' '{print NF}' <<<"${GPU_IDS}")"
  else
    FSDP_DEVICES=8
  fi
fi

MEM_LIMIT_MB="${MEM_LIMIT_MB:-5000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
SMOKE_BATCH_SIZE="${SMOKE_BATCH_SIZE:-8}"
LONG_BATCH_SIZE="${LONG_BATCH_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LONG_STAGE1_STEPS="${LONG_STAGE1_STEPS:-10000}"
LONG_STAGE2_STEPS="${LONG_STAGE2_STEPS:-30000}"
LONG_STAGE3_STEPS="${LONG_STAGE3_STEPS:-10000}"
LONG_WANDB_ENABLED="${LONG_WANDB_ENABLED:-true}"
RUN_LONG="${RUN_LONG:-true}"
STAGE1_CONFIG="${STAGE1_CONFIG:-pi05_larmoe_libero_stage1}"
STAGE2_CONFIG="${STAGE2_CONFIG:-pi05_larmoe_libero_stage2}"
STAGE3_CONFIG="${STAGE3_CONFIG:-pi05_larmoe_libero_stage3}"
CHECK_LOCAL_LIBERO_SUITES="${CHECK_LOCAL_LIBERO_SUITES:-true}"

OUT_DIR="${ROOT}/outputs/${PIPELINE_ID}"
LOG_DIR="${ROOT}/logs"
LOG_FILE="${LOG_DIR}/${PIPELINE_ID}.log"
STATUS_FILE="${OUT_DIR}/status.tsv"

mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${CKPT_BASE}" "${HF_HOME}"
touch "${STATUS_FILE}" "${LOG_FILE}"

exec > >(tee -a "${LOG_FILE}") 2>&1

cd "${ROOT}"

export OPENPI_DATA_HOME
export HF_HOME
export OPENPI_LOCAL_LIBERO_ROOT
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export WANDB_MODE="${WANDB_MODE:-offline}"

status() {
  local state="$1"
  local detail="${2:-}"
  printf '%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "${state}" "${detail}" | tee -a "${STATUS_FILE}"
}

expected_gpu_count() {
  if [[ -n "${GPU_IDS}" ]]; then
    awk -F',' '{print NF}' <<<"${GPU_IDS}"
  else
    nvidia-smi --query-gpu=index --format=csv,noheader,nounits | wc -l | tr -d ' '
  fi
}

EXPECTED_GPU_COUNT="${EXPECTED_GPU_COUNT:-$(expected_gpu_count)}"

on_error() {
  local line="$1"
  local cmd="$2"
  status "failed" "line=${line} cmd=${cmd}"
  exit 1
}
trap 'on_error "${LINENO}" "${BASH_COMMAND}"' ERR

gpu_snapshot() {
  if [[ -n "${GPU_IDS}" ]]; then
    nvidia-smi -i "${GPU_IDS}" --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
  else
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
  fi
}

all_gpus_idle() {
  local count=0
  local line mem
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    count=$((count + 1))
    mem="$(awk -F',' '{gsub(/ /, "", $2); print $2}' <<<"${line}")"
    if [[ "${mem}" -ge "${MEM_LIMIT_MB}" ]]; then
      return 1
    fi
  done < <(gpu_snapshot)

  [[ "${count}" -eq "${EXPECTED_GPU_COUNT}" ]]
}

wait_for_gpus() {
  status "waiting_for_gpus" "gpu_ids=${GPU_IDS:-all} threshold_mb=${MEM_LIMIT_MB} poll_seconds=${POLL_SECONDS}"
  while ! all_gpus_idle; do
    date --iso-8601=seconds
    gpu_snapshot
    if [[ -n "${GPU_IDS}" ]]; then
      nvidia-smi pmon -i "${GPU_IDS}" -c 1 || true
    else
      nvidia-smi pmon -c 1 || true
    fi
    sleep "${POLL_SECONDS}"
  done
  status "gpus_idle" "gpu_ids=${GPU_IDS:-all} below ${MEM_LIMIT_MB} MB"
  gpu_snapshot
}

run_train() {
  local config_name="$1"
  local exp_name="$2"
  local steps="$3"
  local batch_size="$4"
  shift 4

  status "start_train" "config=${config_name} exp=${exp_name} steps=${steps} batch=${batch_size}"
  "${PYTHON_BIN}" scripts/train.py "${config_name}" \
    --exp-name="${exp_name}" \
    --checkpoint-base-dir="${CKPT_BASE}" \
    --batch-size="${batch_size}" \
    --num-train-steps="${steps}" \
    --num-workers="${NUM_WORKERS}" \
    --fsdp-devices="${FSDP_DEVICES}" \
    --overwrite \
    "$@"
  status "done_train" "config=${config_name} exp=${exp_name}"
}

require_params() {
  local path="$1"
  if [[ ! -e "${path}" ]]; then
    status "missing_params" "${path}"
    return 1
  fi
}

wandb_args=()
if [[ "${LONG_WANDB_ENABLED}" == "false" || "${LONG_WANDB_ENABLED}" == "0" ]]; then
  wandb_args+=(--no-wandb-enabled)
fi

status "pipeline_start" "id=${PIPELINE_ID} root=${ROOT}"
status "env" "data_root=${OPENPI_LOCAL_LIBERO_ROOT} openpi_data_home=${OPENPI_DATA_HOME} ckpt_base=${CKPT_BASE} wandb_mode=${WANDB_MODE} gpu_ids=${GPU_IDS:-all} fsdp_devices=${FSDP_DEVICES} stage_configs=${STAGE1_CONFIG},${STAGE2_CONFIG},${STAGE3_CONFIG}"

if [[ "${CHECK_LOCAL_LIBERO_SUITES}" != "false" && "${CHECK_LOCAL_LIBERO_SUITES}" != "0" ]]; then
  for suite in libero_spatial_no_noops_lerobot libero_object_no_noops_lerobot libero_goal_no_noops_lerobot libero_10_no_noops_lerobot; do
    if [[ ! -d "${OPENPI_LOCAL_LIBERO_ROOT}/${suite}" ]]; then
      status "missing_dataset" "${OPENPI_LOCAL_LIBERO_ROOT}/${suite}"
      exit 1
    fi
  done
fi

wait_for_gpus

SMOKE_TS="$(date +%Y%m%d_%H%M%S)"
SMOKE_STAGE1_EXP="pi05_larmoe_smoke_stage1_${SMOKE_TS}"
SMOKE_STAGE2_EXP="pi05_larmoe_smoke_stage2_${SMOKE_TS}"
SMOKE_STAGE3_EXP="pi05_larmoe_smoke_stage3_${SMOKE_TS}"

run_train "${STAGE1_CONFIG}" "${SMOKE_STAGE1_EXP}" 2 "${SMOKE_BATCH_SIZE}" --no-wandb-enabled
SMOKE_STAGE1_PARAMS="${CKPT_BASE}/${STAGE1_CONFIG}/${SMOKE_STAGE1_EXP}/1/params"
require_params "${SMOKE_STAGE1_PARAMS}"

run_train "${STAGE2_CONFIG}" "${SMOKE_STAGE2_EXP}" 2 "${SMOKE_BATCH_SIZE}" \
  --no-wandb-enabled \
  --weight-loader.params-path="${SMOKE_STAGE1_PARAMS}"
SMOKE_STAGE2_PARAMS="${CKPT_BASE}/${STAGE2_CONFIG}/${SMOKE_STAGE2_EXP}/1/params"
require_params "${SMOKE_STAGE2_PARAMS}"

run_train "${STAGE3_CONFIG}" "${SMOKE_STAGE3_EXP}" 2 "${SMOKE_BATCH_SIZE}" \
  --no-wandb-enabled \
  --weight-loader.params-path="${SMOKE_STAGE2_PARAMS}"
SMOKE_STAGE3_PARAMS="${CKPT_BASE}/${STAGE3_CONFIG}/${SMOKE_STAGE3_EXP}/1/params"
require_params "${SMOKE_STAGE3_PARAMS}"
status "smoke_passed" "stage1=${SMOKE_STAGE1_PARAMS} stage2=${SMOKE_STAGE2_PARAMS} stage3=${SMOKE_STAGE3_PARAMS}"

if [[ "${RUN_LONG}" == "false" || "${RUN_LONG}" == "0" ]]; then
  status "pipeline_complete" "smoke_only=true stage1=${SMOKE_STAGE1_PARAMS} stage2=${SMOKE_STAGE2_PARAMS} stage3=${SMOKE_STAGE3_PARAMS}"
  exit 0
fi

LONG_STAGE1_EXP="${PIPELINE_ID}_stage1_10k"
LONG_STAGE2_EXP="${PIPELINE_ID}_stage2_30k"
LONG_STAGE3_EXP="${PIPELINE_ID}_stage3_10k"

run_train "${STAGE1_CONFIG}" "${LONG_STAGE1_EXP}" "${LONG_STAGE1_STEPS}" "${LONG_BATCH_SIZE}" "${wandb_args[@]}"
LONG_STAGE1_PARAMS="${CKPT_BASE}/${STAGE1_CONFIG}/${LONG_STAGE1_EXP}/$((LONG_STAGE1_STEPS - 1))/params"
require_params "${LONG_STAGE1_PARAMS}"

run_train "${STAGE2_CONFIG}" "${LONG_STAGE2_EXP}" "${LONG_STAGE2_STEPS}" "${LONG_BATCH_SIZE}" \
  "${wandb_args[@]}" \
  --weight-loader.params-path="${LONG_STAGE1_PARAMS}"
LONG_STAGE2_PARAMS="${CKPT_BASE}/${STAGE2_CONFIG}/${LONG_STAGE2_EXP}/$((LONG_STAGE2_STEPS - 1))/params"
require_params "${LONG_STAGE2_PARAMS}"

run_train "${STAGE3_CONFIG}" "${LONG_STAGE3_EXP}" "${LONG_STAGE3_STEPS}" "${LONG_BATCH_SIZE}" \
  "${wandb_args[@]}" \
  --weight-loader.params-path="${LONG_STAGE2_PARAMS}"
LONG_STAGE3_PARAMS="${CKPT_BASE}/${STAGE3_CONFIG}/${LONG_STAGE3_EXP}/$((LONG_STAGE3_STEPS - 1))/params"
require_params "${LONG_STAGE3_PARAMS}"

status "pipeline_complete" "stage1=${LONG_STAGE1_PARAMS} stage2=${LONG_STAGE2_PARAMS} stage3=${LONG_STAGE3_PARAMS}"
