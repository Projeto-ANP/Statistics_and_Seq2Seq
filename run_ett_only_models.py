#!/usr/bin/env python3
"""Regenerate the six `ONLY_*` ETT models on the corrected time grid.

The five misaligned models
--------------------------
`ONLY_CWT_catboost`, `ONLY_DWT_catboost`, `ONLY_DWT_rf`, `ONLY_FT_catboost`
and `ONLY_FT_rf` were generated on 15-minute ETTm bars (and on a mislabelled
15-minute grid for ETTh). The rest of the pool is on 30-minute ETTm bars and
hourly ETTh bars.

This runner uses the corrected files from `forecasting_datasets_fixed/` and
writes to a separate results root, so the original result CSVs are untouched.

It generates all six `ONLY_*` models, including `ONLY_CWT_rf`. That one is
already aligned for ETTm, but regenerating it keeps the six consistent and
fixes its ETTh timestamps.

Usage
-----
    python run_ett_only_models.py --processes 6

Then inspect:
    timeseries/mestrado/resultados_ett_fix/timeseries/mestrado/resultados/ONLY_*/normal/*.csv

If the verification passes, copy the four ETT CSVs over the originals after
backing them up.
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

# Importing the original module gives us the exact same generator used for the
# rest of the individual models. The `__main__` block does not run on import.
import run_tsf_regressors as R  # noqa: E402
from combinations import aux as aux_mod  # noqa: E402
from streamfuels.datasets import DatasetLoader  # noqa: E402

DATASETS = ["ETTH1", "ETTH2", "ETTM1", "ETTM2"]
CONFIGS = [
    ("catboost", "CWT"),
    ("catboost", "DWT"),
    ("catboost", "FT"),
    ("rf", "CWT"),
    ("rf", "DWT"),
    ("rf", "FT"),
]


def run_tasks(tasks: list[tuple], processes: int) -> None:
    """Run the original generator, one task per (dataset, series, config)."""
    with Pool(processes=processes) as pool:
        pool.map(R.run_tsf_image_series, tasks)


def build_tasks(
    tsf_dir: Path,
    datasets: list[str],
    configs: list[tuple[str, str]],
    series_indices: list[int] | None = None,
) -> list[tuple]:
    tasks: list[tuple] = []
    loader = DatasetLoader()
    for dataset in datasets:
        path = tsf_dir / f"{dataset}.tsf"
        if not path.exists():
            raise FileNotFoundError(path)
        df, metadata = loader.read_tsf(path_tsf=str(path))
        df["series_value"] = df["series_value"].apply(np.array)
        frequency = metadata["frequency"]
        horizon = metadata["horizon"]
        if horizon is None:
            horizon = {"hourly": 24, "half_hourly": 48, "15min": 96}.get(frequency)
        print(f"{dataset}: {len(df)} series, freq={frequency}, horizon={horizon}, file={path}")
        indices = (
            list(range(len(df))) if series_indices is None else list(series_indices)
        )
        for idx in indices:
            if idx < 0 or idx >= len(df):
                raise IndexError(
                    f"series index {idx} out of range for {dataset} ({len(df)} series)"
                )
        for regr, transform in configs:
            for i in indices:
                tasks.append(
                    (
                        frequency,
                        horizon,
                        df.iloc[i],
                        i,
                        regr,
                        dataset,
                        transform,
                        True,  # only_features=True -> ONLY_{transform}
                    )
                )
    return tasks


def model_name(regr: str, transform: str) -> str:
    return f"ONLY_{transform}_{regr}"


def verify(out_root: Path, datasets: list[str], configs: list[tuple[str, str]]) -> bool:
    """Compare each generated CSV's `test` column with the aligned reference."""
    ref_root = REPO / "timeseries" / "mestrado" / "resultados"
    ok = True
    for dataset in datasets:
        ref_path = ref_root / "ARIMA" / "normal" / f"{dataset}.csv"
        if not ref_path.exists():
            print(f"[verify] missing reference {ref_path}")
            ok = False
            continue
        ref = pd.read_csv(ref_path, sep=";")
        ref = ref.sort_values(["dataset_index", "start_test"])
        for regr, transform in configs:
            model = model_name(regr, transform)
            path = out_root / "timeseries" / "mestrado" / "resultados" / model / "normal" / f"{dataset}.csv"
            if not path.exists():
                print(f"[verify] MISSING {path}")
                ok = False
                continue
            got = pd.read_csv(path, sep=";")
            got = got.sort_values(["dataset_index", "start_test"])
            if len(got) != len(ref):
                print(f"[verify] {dataset} {model}: {len(got)} rows vs {len(ref)}")
                ok = False
                continue
            worst = 0.0
            bad = 0
            for idx in sorted(ref["dataset_index"].unique()):
                r = ref[ref["dataset_index"] == idx].reset_index(drop=True)
                g = got[got["dataset_index"] == idx].reset_index(drop=True)
                if len(r) != len(g):
                    bad += 1
                    continue
                for pos in range(len(r)):
                    rv = aux_mod.extract_values(r.iloc[pos]["test"])
                    gv = aux_mod.extract_values(g.iloc[pos]["test"])
                    if len(rv) != len(gv):
                        bad += 1
                        continue
                    diff = float(np.nanmax(np.abs(np.asarray(rv) - np.asarray(gv))))
                    worst = max(worst, diff)
                    if not np.allclose(rv, gv, rtol=1e-4, atol=1e-4, equal_nan=True):
                        bad += 1
            status = "OK" if bad == 0 else f"FAIL ({bad} windows)"
            print(f"[verify] {dataset} {model}: {status}, max|test diff|={worst:.2e}")
            ok = ok and bad == 0
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tsf-dir",
        type=Path,
        default=REPO.parent / "forecasting_datasets_fixed",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=REPO / "timeseries" / "mestrado" / "resultados_ett_fix",
    )
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument(
        "--series",
        nargs="+",
        type=int,
        default=None,
        help="restrict to these dataset_index values (e.g. --series 0 1)",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[f"{r}:{t}" for r, t in CONFIGS],
        help="e.g. catboost:CWT rf:DWT",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the final comparison against the ARIMA reference CSVs",
    )
    args = parser.parse_args()

    configs = []
    for item in args.configs:
        regr, transform = item.split(":", 1)
        configs.append((regr, transform))

    if not args.verify_only:
        tasks = build_tasks(args.tsf_dir, args.datasets, configs, args.series)
        print(f"Total tasks: {len(tasks)}")
        args.out_root.mkdir(parents=True, exist_ok=True)
        os.chdir(args.out_root)
        run_tasks(tasks, args.processes)

    print(f"\nOutput root: {args.out_root}")
    if args.no_verify:
        print("Verification skipped (--no-verify).")
        return 0
    return 0 if verify(args.out_root, args.datasets, configs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
