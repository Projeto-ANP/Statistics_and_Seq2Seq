#!/usr/bin/env bash
# Run CARTE with the fixed 14-model pool on all seven datasets.
#
# This is the fair comparison for the 14-model validation. It uses the same V12
# configuration and the same gpt-oss:20b / reasoning=low / seed 11 as the main
# reported runs, changing only the model pool.
#
# Usage:
#   GPU=1 nohup bash run_14models_carte.sh > logs/carte_14models_seed11.log 2>&1 &
#
# Output:
#   timeseries/mestrado/resultados/orchestrator_react_14modelos_seed11/
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

GPU="${GPU:-1}"
VERSION="${VERSION:-14modelos_seed11}"

MODELS=(
  ARIMA ETS THETA rf catboost
  CWT_rf DWT_rf FT_rf
  CWT_catboost DWT_catboost FT_catboost
  ONLY_CWT_rf
  NaiveSeasonal NaiveMovingAverage
)

DATASETS=(
  ANP_MONTHLY
  NN5_WEEKLY_DATASET
  M4_WEEKLY_DATASET
  ETTH1
  ETTH2
  ETTM1
  ETTM2
)

declare -A SOURCES=(
  [ANP_MONTHLY]="mes_11_venda_mensal.tsf"
  [NN5_WEEKLY_DATASET]="nn5_weekly_dataset.tsf"
  [M4_WEEKLY_DATASET]="m4_weekly_dataset.tsf"
  [ETTH1]="ETTH1.tsf"
  [ETTH2]="ETTH2.tsf"
  [ETTM1]="ETTM1.tsf"
  [ETTM2]="ETTM2.tsf"
)

V12_FLAGS=(
  --llm-seed 11
  --prompt-v2
  --catalog-v2
  --no-early-stop
  --scoring-budget
  --direct-preparation
  --max-iterations 12
  --max-total-turns 24
  --temperature 0.7
  --score-preset smape_only
  --score-window-mode weighted
  --no-agent-score-preset
  --no-seed-attempts
  --no-best-single
  --final-strategy seasonal_guard
  --final-selector-max-candidates 10
  --seasonal-guard-min-gap 0.10
)

for ds in "${DATASETS[@]}"; do
  echo "== CARTE 14 $ds $(date '+%F %T')"
  python3 run_tsf_orchestrator.py \
    --dataset "$ds" \
    --source "${SOURCES[$ds]}" \
    --source-dir ../forecasting_datasets \
    --combinator gpt-oss:20b \
    --reasoning low \
    --gpu "$GPU" \
    --models "${MODELS[@]}" \
    --version "$VERSION" \
    "${V12_FLAGS[@]}"
done

echo "done $(date '+%F %T')"
