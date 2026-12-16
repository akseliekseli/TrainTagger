#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/eos/home-a/asuutari/projects/TrainTagger"
PYTHON="/eos/home-a/asuutari/conda-envs/tagger/bin/python"
DATA_DIR="/eos/home-a/asuutari/FastPUPPI/all-testing-XtoHH140-minbias-rebuild/"
MODEL_DIR="/eos/home-a/asuutari/FastPUPPI/models/baseline_sc8_HGQ2_full_retry"
CONFIG="${PROJECT_DIR}/tagger/model/configs/baseline_sc8_HGQ2.yaml"

cd "${PROJECT_DIR}"

echo "Starting training at $(date)"

"${PYTHON}" -u -m tagger.train.train \
    --yaml_config "${REPOSITORY}/tagger/model/configs/${MODEL_CONFIG}" \
    --data-dir "${DATA_DIR}" \
    --test-data-dirs \
    "${DATA_DIR}/signal_process_data/XtoHH" \
    "${DATA_DIR}/signal_process_data/MinBias" \
    --class-config "${CLASS_CONFIG}" \
    --output "${MODEL_DIR}" \
    --percent "${PERCENT}" \
    --ebops "${EBOPS}"

echo "Starting plotting"

"${PYTHON}" -u -m tagger.train.train \
    --plot-basic \
    --data-dir "${DATA_DIR}" \
    --output "${MODEL_DIR}"

echo "Plotting completed at $(date)"
echo "Results saved in: ${MODEL_DIR}"
