#!/usr/bin/env python3
"""Build timeseries/ijcnn with the 19 corrected individual models.

For ETTM1/ETTM2, the five previously misaligned models come from
timeseries/mestrado/resultados_ett_fix. The other 14 come from the original
results. For ETTh1/ETTh2, the six ONLY_* models had only timestamp labels wrong;
they are relabelled to the hourly reference without changing values.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "timeseries" / "mestrado" / "resultados"
FIX = ROOT / "timeseries" / "mestrado" / "resultados_ett_fix" / "timeseries" / "mestrado" / "resultados"
DST = ROOT / "timeseries" / "ijcnn"

MODELS = [
    "ARIMA", "ETS", "THETA", "rf", "catboost",
    "CWT_rf", "DWT_rf", "FT_rf",
    "CWT_catboost", "DWT_catboost", "FT_catboost",
    "ONLY_CWT_catboost", "ONLY_CWT_rf",
    "ONLY_DWT_catboost", "ONLY_DWT_rf",
    "ONLY_FT_catboost", "ONLY_FT_rf",
    "NaiveSeasonal", "NaiveMovingAverage",
]
DATASETS = ["ANP_MONTHLY", "NN5_WEEKLY_DATASET", "M4_WEEKLY_DATASET", "ETTH1", "ETTH2", "ETTM1", "ETTM2"]
CORRECTED_ETTM = {
    "ONLY_CWT_catboost", "ONLY_DWT_catboost", "ONLY_DWT_rf",
    "ONLY_FT_catboost", "ONLY_FT_rf",
}
ONLY_MODELS = {
    "ONLY_CWT_catboost", "ONLY_CWT_rf", "ONLY_DWT_catboost",
    "ONLY_DWT_rf", "ONLY_FT_catboost", "ONLY_FT_rf",
}


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def relabel_etth(model: str, dataset: str) -> None:
    src = SRC / model / "normal" / f"{dataset}.csv"
    ref = SRC / "ARIMA" / "normal" / f"{dataset}.csv"
    d = read(src)
    r = read(ref)
    d = d.sort_values(["dataset_index", "start_test"]).reset_index(drop=True)
    r = r.sort_values(["dataset_index", "start_test"]).reset_index(drop=True)
    if len(d) != len(r):
        raise ValueError(f"{model} {dataset}: {len(d)} rows vs {len(r)} reference rows")
    for idx in sorted(r.dataset_index.unique()):
        dg = d[d.dataset_index == idx].reset_index(drop=True)
        rg = r[r.dataset_index == idx].reset_index(drop=True)
        if len(dg) != len(rg):
            raise ValueError(f"{model} {dataset} idx={idx}: rows {len(dg)} vs {len(rg)}")
        for pos in range(len(dg)):
            dv = np.asarray(eval(dg.iloc[pos]["test"]), dtype=float)
            rv = np.asarray(eval(rg.iloc[pos]["test"]), dtype=float)
            if not np.allclose(dv, rv, rtol=1e-4, atol=1e-4, equal_nan=True):
                raise ValueError(f"{model} {dataset} idx={idx} window={pos}: test values differ")
            d.loc[dg.index[pos], "start_test"] = rg.iloc[pos]["start_test"]
            d.loc[dg.index[pos], "final_test"] = rg.iloc[pos]["final_test"]
    out = DST / model / "normal" / f"{dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.sort_values(["dataset_index", "start_test"]).to_csv(out, sep=";", index=False)


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        for dataset in DATASETS:
            if model in CORRECTED_ETTM and dataset in ("ETTM1", "ETTM2"):
                src = FIX / model / "normal" / f"{dataset}.csv"
            else:
                src = SRC / model / "normal" / f"{dataset}.csv"
            out = DST / model / "normal" / f"{dataset}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)

    # ETTh1/ETTh2: fix only the timestamp labels of the six ONLY_* files.
    for model in sorted(ONLY_MODELS):
        for dataset in ("ETTH1", "ETTH2"):
            relabel_etth(model, dataset)

    # Verify every model against the ARIMA reference on every dataset.
    worst = 0.0
    for dataset in DATASETS:
        ref = read(DST / "ARIMA" / "normal" / f"{dataset}.csv").sort_values(["dataset_index", "start_test"]).reset_index(drop=True)
        for model in MODELS:
            d = read(DST / model / "normal" / f"{dataset}.csv").sort_values(["dataset_index", "start_test"]).reset_index(drop=True)
            if len(d) != len(ref):
                raise ValueError(f"verify {model} {dataset}: {len(d)} rows vs {len(ref)}")
            for i in range(len(ref)):
                a = np.asarray(eval(d.iloc[i]["test"]), dtype=float)
                b = np.asarray(eval(ref.iloc[i]["test"]), dtype=float)
                if not np.allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True):
                    raise ValueError(f"verify {model} {dataset} row={i}: test mismatch")
                worst = max(worst, float(np.nanmax(np.abs(a - b))))
    print(f"ok: {len(MODELS)} models x {len(DATASETS)} datasets = {len(MODELS)*len(DATASETS)} files, max test diff={worst:.2e}")


if __name__ == "__main__":
    main()
