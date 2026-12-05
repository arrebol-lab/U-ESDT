#!/usr/bin/env python3
"""Aggregate benchmark runs and compare against the published paper reference."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BENCH_DIR / "results" / "uesdt_runs.csv"
PAPER_REF = BENCH_DIR / "paper_reference_uesdt.csv"


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["R2", "MSE", "NRMSE", "Complexity", "Observed_NFE", "Wall_Time_s"]
    rows = []
    for (dataset, method), group in df.groupby(["Dataset", "Method"], sort=False):
        row: dict[str, object] = {"Dataset": dataset, "Method": method, "n_runs": len(group)}
        for metric in metrics:
            vals = group[metric].dropna().astype(float)
            n = len(vals)
            mean = float(vals.mean()) if n else np.nan
            sd = float(vals.std(ddof=1)) if n > 1 else np.nan
            half = float(t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else np.nan
            row.update(
                {
                    f"{metric}_mean": mean,
                    f"{metric}_sd": sd,
                    f"{metric}_ci95_low": mean - half if n > 1 else np.nan,
                    f"{metric}_ci95_high": mean + half if n > 1 else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze U-ESDT benchmark runs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Benchmark CSV path")
    parser.add_argument("--output", type=Path, default=None, help="Summary CSV output path")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    ok = df[df["success"].astype(str).str.lower().eq("true")].copy()
    summary = aggregate(ok)

    out_path = args.output or args.input.with_name("dataset_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"Wrote summary: {out_path}")

    if PAPER_REF.exists():
        ref = pd.read_csv(PAPER_REF)
        merged = summary[summary["Method"] == "U-ESDT"].merge(
            ref, on="Dataset", suffixes=("_local", "_paper")
        )
        if not merged.empty:
            merged["NRMSE_rel_diff_pct"] = (
                (merged["NRMSE_mean_local"] - merged["NRMSE_mean_paper"])
                / merged["NRMSE_mean_paper"]
                * 100.0
            )
            merged["R2_abs_diff"] = merged["R2_mean_local"] - merged["R2_mean_paper"]
            cols = [
                "Dataset",
                "n_runs_local",
                "NRMSE_mean_paper",
                "NRMSE_mean_local",
                "NRMSE_rel_diff_pct",
                "R2_mean_paper",
                "R2_mean_local",
                "Complexity_mean_paper",
                "Complexity_mean_local",
            ]
            print("\nComparison vs. published paper reference:")
            print(merged[cols].to_string(index=False))


if __name__ == "__main__":
    main()
