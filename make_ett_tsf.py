#!/usr/bin/env python3
"""Build corrected ETT .tsf files for the 30-minute / hourly pool.

Why this exists
---------------
The original ETT files in `forecasting_datasets/` have two problems:

* `ETTH1.tsf` and `ETTH2.tsf` contain 7 series with 17,420 hourly points,
  but their header says `@frequency 15min`. The values are hourly. The wrong
  header is what produced the 2016-12-29 timestamps in the six `ONLY_*`
  result files.
* `ETTM1.tsf` and `ETTM2.tsf` are the raw 15-minute series. The main pool
  was generated on 30-minute bars, i.e. the mean of two consecutive 15-minute
  points. To regenerate the five misaligned models on the same grid we need a
  30-minute version.

This script writes corrected copies to `forecasting_datasets_fixed/` and does
not touch the originals.

Usage
-----
    python make_ett_tsf.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "forecasting_datasets"
DST = Path(__file__).resolve().parent.parent / "forecasting_datasets_fixed"

FILES = {
    "ETTH1": ("ETTH1.tsf", "hourly", 1),
    "ETTH2": ("ETTH2.tsf", "hourly", 1),
    "ETTM1": ("ETTM1.tsf", "half_hourly", 2),
    "ETTM2": ("ETTM2.tsf", "half_hourly", 2),
}


def parse_tsf(path: Path):
    header: list[str] = []
    rows: list[tuple[str, str, list[float]]] = []
    in_data = False
    for line in path.read_text().splitlines():
        if line.strip() == "@data":
            in_data = True
            header.append(line)
            continue
        if not in_data:
            header.append(line)
            continue
        if not line.strip() or line.startswith("#"):
            continue
        name, start, values = line.split(":", 2)
        parsed = [float(v) for v in values.split(",") if v.strip()]
        rows.append((name, start, parsed))
    return header, rows


def build(src_dir: Path, src_name: str, freq: str, factor: int):
    header, rows = parse_tsf(src_dir / src_name)
    out_header = []
    for line in header:
        if line.startswith("@frequency"):
            out_header.append(f"@frequency {freq}")
        elif "OT (Oil Temperature) time series" in line:
            series = src_name.replace(".tsf", "")
            if factor > 1:
                out_header.append(
                    f"# This dataset contains the 7 ETT series from {series}, "
                    f"mean-resampled to 30-minute bars."
                )
            else:
                out_header.append(
                    f"# This dataset contains the 7 ETT series from {series}, hourly."
                )
        else:
            out_header.append(line)

    out_rows = []
    for name, start, values in rows:
        arr = np.asarray(values, dtype=float)
        if factor > 1:
            if arr.size % factor != 0:
                raise ValueError(f"{src_name} {name}: {arr.size} points not divisible by {factor}")
            arr = arr.reshape(-1, factor).mean(axis=1)
        out_rows.append((name, start, arr))

    lengths = {len(v) for _, _, v in out_rows}
    if len(lengths) != 1:
        raise ValueError(f"{src_name}: series have different lengths: {sorted(lengths)}")
    return out_header, out_rows


def write_tsf(path: Path, header: list[str], rows: list[tuple[str, str, np.ndarray]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for line in header:
            f.write(line + "\n")
        for name, start, values in rows:
            body = ",".join(f"{float(v):.10f}" for v in values)
            f.write(f"{name}:{start}:{body}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--dst", type=Path, default=DST)
    args = parser.parse_args()

    for dataset, (src_name, freq, factor) in FILES.items():
        header, rows = build(args.src, src_name, freq, factor)
        out = args.dst / f"{dataset}.tsf"
        write_tsf(out, header, rows)
        n = len(rows[0][2])
        print(f"{out}  series={len(rows)}  points={n}  freq={freq}  factor={factor}")

        if dataset == "ETTH1" and n != 17420:
            raise ValueError("ETTh1 should have 17,420 hourly points")
        if dataset == "ETTH2" and n != 17420:
            raise ValueError("ETTh2 should have 17,420 hourly points")
        if dataset == "ETTM1" and n != 34840:
            raise ValueError("ETTm1 should have 34,840 half-hourly points")
        if dataset == "ETTM2" and n != 34840:
            raise ValueError("ETTm2 should have 34,840 half-hourly points")


if __name__ == "__main__":
    main()
