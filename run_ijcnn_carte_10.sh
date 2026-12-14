#!/usr/bin/env bash
# Run the 10 CARTE executions with the corrected 19-model pool in
# timeseries/ijcnn, one folder per run:
#
#   timeseries/ijcnn/CARTE/CARTE_run_1/ ... CARTE_run_10/
#
# After all runs, make_carte_mean.py writes the mean CSVs directly in
# timeseries/ijcnn/CARTE/ (ANP_MONTHLY.csv, ETTH1.csv, ...), using the same
# format as the existing orchestrator_react_consist_seed11_20_mean folder.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs timeseries/ijcnn/CARTE

GPU="${GPU:-1}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export REACT_OLLAMA_URL="http://127.0.0.1:$((11434 + GPU))"
export OLLAMA_NUM_CTX=16384

MODELS=(
  ARIMA ETS THETA rf catboost
  CWT_rf DWT_rf FT_rf
  CWT_catboost DWT_catboost FT_catboost
  ONLY_CWT_catboost ONLY_CWT_rf
  ONLY_DWT_catboost ONLY_DWT_rf
  ONLY_FT_catboost ONLY_FT_rf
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

OUT="./timeseries/ijcnn/CARTE"
RESULTS="./timeseries/ijcnn"

for i in $(seq 1 10); do
  seed=$((10 + i))
  version="CARTE_run_${i}"
  tmp="${OUT}/orchestrator_react_${version}"
  target="${OUT}/${version}"

  rm -rf "${tmp}" "${target}"
  echo "=== run ${i} seed ${seed} $(date '+%F %T') ==="

  for ds in "${DATASETS[@]}"; do
    echo "  dataset ${ds}"
    python3 run_tsf_orchestrator.py \
      --dataset "${ds}" \
      --source "${SOURCES[$ds]}" \
      --source-dir ../forecasting_datasets \
      --results-dir "${RESULTS}" \
      --output-dir "${OUT}" \
      --combinator gpt-oss:20b \
      --version "${version}" \
      --gpu "${GPU}" \
      --reasoning low \
      --llm-seed "${seed}" \
      --models "${MODELS[@]}" \
      "${V12_FLAGS[@]}"
  done

  for ds in "${DATASETS[@]}"; do
    if [ ! -f "${tmp}/${ds}.csv" ]; then
      echo "ERROR: missing ${tmp}/${ds}.csv" >&2
      exit 1
    fi
  done

  mv "${tmp}" "${target}"
  echo "=== finished run ${i} $(date '+%F %T') ==="
done

python3 make_carte_mean.py

echo "=== all runs and mean done $(date '+%F %T') ==="
