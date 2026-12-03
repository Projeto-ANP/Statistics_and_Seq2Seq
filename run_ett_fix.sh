#!/usr/bin/env bash
# Regenerate the six ONLY_* ETT models on the corrected grid.
#
# Run from the repository root:
#   bash run_ett_fix.sh
#   bash run_ett_fix.sh 8        # 8 worker processes
#
# Output goes to:
#   timeseries/mestrado/resultados_ett_fix/
#
# The original CSVs in timeseries/mestrado/resultados/ are not touched.
set -euo pipefail

cd "$(dirname "$0")"

PROCESSES="${1:-6}"

echo "== 1/2 Building corrected TSF files =="
python make_ett_tsf.py

echo
echo "== 2/2 Generating ONLY_* models for ETTH1, ETTH2, ETTM1, ETTM2 =="
python run_ett_only_models.py --processes "$PROCESSES"

echo
echo "Done. Check the verification lines above."
echo "New results: timeseries/mestrado/resultados_ett_fix/timeseries/mestrado/resultados/"
echo "Originals:   timeseries/mestrado/resultados/"
