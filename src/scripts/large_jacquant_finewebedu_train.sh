#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. JacQuant uses the same large-QAT launcher as STE,
# AQG, and QTrust so optimizer, scheduler, data-resume, and output behavior
# remain directly comparable across baselines.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

MODEL_PRESET=${MODEL_PRESET:-llama-3-1b} \
NUM_GPUS=${NUM_GPUS:-1} \
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8} \
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2} \
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-2048} \
MAX_STEPS=${MAX_STEPS:-240000} \
TRAIN_TOKENS=${TRAIN_TOKENS:-20000000000} \
SAVE_STEPS=${SAVE_STEPS:-2000} \
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1000} \
W_BITS=${W_BITS:-2} \
A_BITS=${A_BITS:-16} \
QAT_BASELINE=jacquant \
JACQUANT_GROUP_SIZE=${JACQUANT_GROUP_SIZE:-128} \
JACQUANT_UPDATE_INTERVAL=${JACQUANT_UPDATE_INTERVAL:-100} \
JACQUANT_PROBE_SIGMA=${JACQUANT_PROBE_SIGMA:-1e-3} \
JACQUANT_BETA=${JACQUANT_BETA:-0.9} \
JACQUANT_EPS=${JACQUANT_EPS:-1e-8} \
bash "${SCRIPT_DIR}/large_standard_finewebedu_train.sh"
