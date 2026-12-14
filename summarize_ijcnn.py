#!/usr/bin/env python3
"""Build the summary tables for timeseries/ijcnn (19 models + 5 baselines)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "timeseries" / "ijcnn"

DATASETS = [
    "ANP_MONTHLY",
    "NN5_WEEKLY_DATASET",
    "M4_WEEKLY_DATASET",
    "ETTH1",
    "ETTH2",
    "ETTM1",
    "ETTM2",
]
N_SERIES = {
    "ANP_MONTHLY": 182,
    "NN5_WEEKLY_DATASET": 111,
    "M4_WEEKLY_DATASET": 359,
    "ETTH1": 7,
    "ETTH2": 7,
    "ETTM1": 7,
    "ETTM2": 7,
}
MODELS = [
    ("ARIMA", "ARIMA"),
    ("ETS", "ETS"),
    ("THETA", "Theta"),
    ("rf", "Random Forest (Original)"),
    ("catboost", "CatBoost (Original)"),
    ("CWT_rf", "Random Forest (Original + CWT)"),
    ("DWT_rf", "Random Forest (Original + DWT)"),
    ("FT_rf", "Random Forest (Original + FT)"),
    ("CWT_catboost", "CatBoost (Original + CWT)"),
    ("DWT_catboost", "CatBoost (Original + DWT)"),
    ("FT_catboost", "CatBoost (Original + FT)"),
    ("ONLY_CWT_catboost", "CatBoost (CWT)"),
    ("ONLY_CWT_rf", "Random Forest (CWT)"),
    ("ONLY_DWT_catboost", "CatBoost (DWT)"),
    ("ONLY_DWT_rf", "Random Forest (DWT)"),
    ("ONLY_FT_catboost", "CatBoost (FT)"),
    ("ONLY_FT_rf", "Random Forest (FT)"),
    ("NaiveSeasonal", "Naive Seasonal"),
    ("NaiveMovingAverage", "Naive Moving Average"),
]
BASELINES = [
    ("mean", "Média"),
    ("median", "Mediana"),
    ("dba", "DBA"),
    ("FFORMA", "FFORMA"),
    ("ADE", "ADE"),
]


def path_for(method: str, kind: str, dataset: str) -> Path:
    if kind == "individual":
        return BASE / method / "normal" / f"{dataset}.csv"
    return BASE / method / f"{dataset}.csv"


def read_last(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df["final_test"] = pd.to_datetime(df["final_test"], errors="coerce")
    df = df.sort_values("final_test", ascending=False)
    df = df.drop_duplicates(subset=["dataset_index"], keep="first")
    return df.sort_values("dataset_index").reset_index(drop=True)


def main() -> None:
    rows = []
    for method, display in MODELS + BASELINES:
        kind = "individual" if (method, display) in MODELS else "baseline"
        per_dataset = {}
        for dataset in DATASETS:
            df = read_last(path_for(method, kind, dataset))
            if len(df) != N_SERIES[dataset]:
                raise ValueError(
                    f"{method} {dataset}: {len(df)} rows vs {N_SERIES[dataset]} series"
                )
            smape = float(df["smape"].mean() * 100.0)
            pocid = float(df["pocid"].mean())
            per_dataset[dataset] = (smape, pocid)
            rows.append(
                {
                    "method": method,
                    "display_name": display,
                    "kind": kind,
                    "dataset": dataset,
                    "n_series": N_SERIES[dataset],
                    "smape_mean": smape,
                    "pocid_mean": pocid,
                }
            )
        mean7_smape = sum(per_dataset[d][0] for d in DATASETS) / len(DATASETS)
        mean7_pocid = sum(per_dataset[d][1] for d in DATASETS) / len(DATASETS)
        total = sum(N_SERIES.values())
        agg_smape = sum(per_dataset[d][0] * N_SERIES[d] for d in DATASETS) / total
        agg_pocid = sum(per_dataset[d][1] * N_SERIES[d] for d in DATASETS) / total
        for label, smape, pocid, n in (
            ("MEAN_7", mean7_smape, mean7_pocid, len(DATASETS)),
            ("ALL_680", agg_smape, agg_pocid, total),
        ):
            rows.append(
                {
                    "method": method,
                    "display_name": display,
                    "kind": kind,
                    "dataset": label,
                    "n_series": n,
                    "smape_mean": smape,
                    "pocid_mean": pocid,
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(BASE / "summary.csv", index=False)

    for metric in ("smape_mean", "pocid_mean"):
        wide = summary.pivot_table(
            index=["method", "display_name", "kind"],
            columns="dataset",
            values=metric,
        )
        order = DATASETS + ["MEAN_7", "ALL_680"]
        wide = wide[order].reset_index()
        suffix = "smape" if metric == "smape_mean" else "pocid"
        wide.to_csv(BASE / f"summary_{suffix}.csv", index=False)
        print(f"saved {BASE / f'summary_{suffix}.csv'}")


if __name__ == "__main__":
    main()
