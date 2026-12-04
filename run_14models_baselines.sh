#!/usr/bin/env bash
# Regenerate the five combination baselines with the fixed 14-model pool on all
# seven datasets. The original results in timeseries/mestrado/resultados are not
# touched: everything goes to resultados/14_modelos_todos/.
set -euo pipefail
cd "$(dirname "$0")"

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

mkdir -p /tmp/opencode/14_modelos_todos_logs

run() {
  local env="$1" method="$2" ds="$3"
  local log="/tmp/opencode/14_modelos_todos_logs/${method}_${ds}.log"
  echo "== $method $ds"
  conda run -n "$env" python -m "combinations.$method" \
    --dataset "$ds" \
    --models "${MODELS[@]}" \
    --exp-name "14_modelos_todos/$method" \
    > "$log" 2>&1
  tail -2 "$log"
}

for ds in "${DATASETS[@]}"; do
  run agno mean "$ds"
  run agno median "$ds"
  run agno dba "$ds"
  run fforma-combinations fforma "$ds"
  run ade-combinations ade "$ds"
done

echo "done"
