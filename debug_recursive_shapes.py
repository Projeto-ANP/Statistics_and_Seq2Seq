#!/usr/bin/env python3
"""Check recursive feature shapes for concatenated vs ONLY representations.

Run on the server (needs pywt, pyts, aeon):

    python -u debug_recursive_shapes.py

The test does not train a model. It builds the training matrix with
`rolling_window_image` and then calls `recursive_step` with a dummy model that
only checks the number of features at every prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import all_functions as A


class DummyModel:
    def __init__(self, n_features: int):
        self.n_features_in_ = int(n_features)

    def predict(self, x):
        got = int(np.asarray(x).shape[1])
        if got != self.n_features_in_:
            raise RuntimeError(
                f"predict got {got} features, expected {self.n_features_in_}"
            )
        return np.zeros(1, dtype=float)


def main() -> int:
    n = 200
    index = pd.date_range("2020-01-01", periods=n, freq="30min")
    values = np.sin(np.arange(n) / 5.0) + np.arange(n) * 0.01
    series = pd.Series(values, index=index)
    window = 24
    horizon = 6

    failures = 0
    for only in (False, True):
        for representation in ("CWT", "DWT", "FT"):
            data = A.rolling_window_image(
                series, window, representation, "bior2.2", 2, only_features=only
            )
            data = data.replace([np.inf, -np.inf], np.nan).dropna()
            if len(data) == 0:
                print(f"{representation:3s} only={only}: empty training matrix")
                failures += 1
                continue

            X = data.iloc[:, :-1]
            y = data.iloc[:, -1]
            print(
                f"{representation:3s} only={only}: "
                f"train_features={X.shape[1]} rows={len(data)}"
            )

            model = DummyModel(X.shape[1])
            try:
                preds = A.recursive_step(
                    X.iloc[[0]],
                    series,
                    model,
                    horizon,
                    window,
                    "log",
                    representation,
                    "bior2.2",
                    2,
                    only_features=only,
                    freq="30min",
                )
                print(f"  recursive ok: {len(preds)} predictions")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"  recursive FAIL: {type(exc).__name__}: {exc}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
