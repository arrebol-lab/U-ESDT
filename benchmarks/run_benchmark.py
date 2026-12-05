#!/usr/bin/env python3
"""Resumable 17-dataset U-ESDT benchmark runner matching the paper protocol."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets as dataset_module
import uesdt

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "uesdt_runs.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 17-task U-ESDT benchmark.")
    parser.add_argument("--runs", type=int, default=30, help="Independent seeds per dataset (default: 30)")
    parser.add_argument("--seed-start", type=int, default=42000, help="Starting seed (default: 42000)")
    parser.add_argument("--nfe", type=int, default=20000, help="Global NFE budget per run (default: 20000)")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-dataset x 1-seed check")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def target_scale(y: np.ndarray) -> tuple[np.ndarray, float]:
    scale = float(np.max(np.abs(y)))
    return (y / scale, scale) if 0.0 < scale < 1e-8 else (y, 1.0)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def run_one(data: dict[str, np.ndarray], seed: int, nfe: int) -> dict:
    seed_all(seed)
    x = np.asarray(data["X"], dtype=float)
    truth = np.asarray(data["y_true"], dtype=float)
    train, scale = target_scale(np.asarray(data["y_noisy"], dtype=float))

    start = time.perf_counter()
    res = uesdt.fit(
        x,
        train,
        seed,
        max_nfe=nfe,
        max_depth=5,
        c_puct=1.0,
        temperature=1.0,
        ridge_lambda=1e-4,
        fast_nfe=32,
        heavy_fraction=0.20,
    )
    elapsed = time.perf_counter() - start

    pred = np.asarray(res.predictions, dtype=float) * scale
    mse = float(np.mean((truth - pred) ** 2))
    yrange = float(np.ptp(truth))
    return {
        "success": True,
        "error": "",
        "R2": compute_r2(truth, pred),
        "MSE": mse,
        "NRMSE": math.sqrt(mse) / yrange if yrange else np.nan,
        "Complexity": int(res.complexity),
        "Wall_Time_s": elapsed,
        "Configured_NFE": nfe,
        "Observed_NFE": int(res.observed_nfe),
        "Observed_MCTS_Iterations": int(res.diagnostics["mcts_iterations"]),
        "Diagnostics": json.dumps(res.diagnostics, separators=(",", ":")),
        "Target_Scale": scale,
        "Expression": res.expression,
        "Predictions": json.dumps(pred.tolist(), separators=(",", ":")),
    }


def atomic_write(rows: list[dict], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    datasets, manifest = dataset_module.load_frozen()
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for row in old.to_dict("records"):
        if row["Dataset_SHA256"] != manifest[row["Dataset"]]["sha256_arrays"]:
            raise SystemExit("Existing CSV and frozen dataset digests disagree")
        if int(row["Configured_NFE"]) != args.nfe:
            raise SystemExit("Cannot resume with a different --nfe budget")

    names = list(datasets) if not args.datasets else args.datasets
    missing = set(names) - set(datasets)
    if missing:
        raise SystemExit(f"Unknown datasets: {sorted(missing)}")

    # Unrecorded warm-up matching the paper's timing protocol.
    warmup_nfe = min(1000, args.nfe)
    print(f"[warm-up] U-ESDT | budget={warmup_nfe}", flush=True)
    run_one(datasets[names[0]], args.seed_start - 1, warmup_nfe)

    runs = 1 if args.smoke else args.runs
    if args.smoke:
        names = names[:2]

    rows = old.to_dict("records")
    done = {
        (str(r["Dataset"]), int(r["Seed"]))
        for r in rows
        if str(r.get("success", False)).lower() == "true"
    }

    total = len(names) * runs
    count = 0
    for name in names:
        for run_idx in range(runs):
            seed = args.seed_start + run_idx
            key = (name, seed)
            if key in done:
                count += 1
                continue
            print(f"[{count + 1}/{total}] {name} | seed={seed}", flush=True)
            base = {
                "Dataset": name,
                "Dataset_SHA256": manifest[name]["sha256_arrays"],
                "Method": "U-ESDT",
                "Run": run_idx + 1,
                "Seed": seed,
            }
            try:
                result = run_one(datasets[name], seed, args.nfe)
            except Exception as exc:
                result = {
                    "success": False,
                    "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    "R2": np.nan,
                    "MSE": np.nan,
                    "NRMSE": np.nan,
                    "Complexity": np.nan,
                    "Wall_Time_s": np.nan,
                    "Configured_NFE": args.nfe,
                    "Observed_NFE": np.nan,
                    "Observed_MCTS_Iterations": np.nan,
                    "Diagnostics": "{}",
                    "Target_Scale": np.nan,
                    "Expression": "",
                    "Predictions": "",
                }
            rows.append({**base, **result})
            atomic_write(rows, out)
            count += 1
    print(f"Completed: {out}")


if __name__ == "__main__":
    main()
