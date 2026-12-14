#!/usr/bin/env python3
"""Average the 10 CARTE runs into the parent CARTE folder.

For each dataset, the output has the same columns and row order as the run CSVs:
dataset_index, final_test, smape, pocid, best_strategy_name. smape and pocid are
the mean over the 10 runs; final_test and best_strategy_name come from run 1,
matching the existing orchestrator_react_consist_seed11_20_mean folder.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "timeseries" / "ijcnn" / "CARTE"
DATASETS = [
    "ANP_MONTHLY",
    "NN5_WEEKLY_DATASET",
    "M4_WEEKLY_DATASET",
    "ETTH1",
    "ETTH2",
    "ETTM1",
    "ETTM2",
]
N_RUNS = 10


def main() -> None:
    for dataset in DATASETS:
        runs = []
        for i in range(1, N_RUNS + 1):
            path = BASE / f"CARTE_run_{i}" / f"{dataset}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            df = pd.read_csv(path, sep=";")
            df = df.sort_values("dataset_index").reset_index(drop=True)
            runs.append(df)

        ref = runs[0]
        for i, df in enumerate(runs[1:], start=2):
            if len(df) != len(ref):
                raise ValueError(
                    f"{dataset} run {i}: {len(df)} rows vs {len(ref)} in run 1"
                )
            if not (df["dataset_index"].values == ref["dataset_index"].values).all():
                raise ValueError(f"{dataset} run {i}: dataset_index order differs")
            if not (df["final_test"].astype(str).values == ref["final_test"].astype(str).values).all():
                raise ValueError(f"{dataset} run {i}: final_test differs from run 1")

        out = pd.DataFrame(
            {
                "dataset_index": ref["dataset_index"],
                "final_test": ref["final_test"],
                "smape": pd.concat([df["smape"] for df in runs], axis=1).mean(axis=1),
                "pocid": pd.concat([df["pocid"] for df in runs], axis=1).mean(axis=1),
                "best_strategy_name": ref["best_strategy_name"],
            }
        )
        out_path = BASE / f"{dataset}.csv"
        out.to_csv(out_path, sep=";", index=False)
        print(f"{out_path}: {len(out)} series")


if __name__ == "__main__":
    main()
