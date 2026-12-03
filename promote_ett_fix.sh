#!/usr/bin/env bash
# Promote the regenerated ONLY_* ETT CSVs into the main results tree.
#
# Default is a dry run. Pass --apply to back up the old files and copy the new
# ones over them.
#
#   bash promote_ett_fix.sh
#   bash promote_ett_fix.sh --apply
set -euo pipefail

cd "$(dirname "$0")"

APPLY=0
if [[ "${1:-}" == "--apply" ]]; then
  APPLY=1
fi

NEW_ROOT="timeseries/mestrado/resultados_ett_fix/timeseries/mestrado/resultados"
OLD_ROOT="timeseries/mestrado/resultados"
BACKUP_ROOT="timeseries/mestrado/resultados/backup_ett_15min"

MODELS=(
  ONLY_CWT_catboost
  ONLY_DWT_catboost
  ONLY_DWT_rf
  ONLY_FT_catboost
  ONLY_FT_rf
  ONLY_CWT_rf
)
DATASETS=(ETTH1 ETTH2 ETTM1 ETTM2)

missing=0
for m in "${MODELS[@]}"; do
  for ds in "${DATASETS[@]}"; do
    f="$NEW_ROOT/$m/normal/$ds.csv"
    if [[ ! -f "$f" ]]; then
      echo "MISSING $f"
      missing=1
    fi
  done
done
if [[ "$missing" -ne 0 ]]; then
  echo "Aborting: some regenerated files are missing."
  exit 1
fi

echo "Regenerated files found for ${#MODELS[@]} models x ${#DATASETS[@]} datasets."
if [[ "$APPLY" -eq 0 ]]; then
  echo "Dry run. Nothing copied. Re-run with --apply to back up and replace."
  exit 0
fi

mkdir -p "$BACKUP_ROOT"
for m in "${MODELS[@]}"; do
  mkdir -p "$BACKUP_ROOT/$m/normal"
  for ds in "${DATASETS[@]}"; do
    old="$OLD_ROOT/$m/normal/$ds.csv"
    if [[ -f "$old" ]]; then
      cp -a "$old" "$BACKUP_ROOT/$m/normal/$ds.csv"
    fi
    cp -a "$NEW_ROOT/$m/normal/$ds.csv" "$old"
    echo "replaced $old"
  done
done

echo
echo "Backup: $BACKUP_ROOT"
echo "Now the ETTm1/ETTm2 pool has 19 aligned models, not 14."
echo "Rerun CARTE and the baselines before comparing, or keep using the old 14-model results explicitly."
