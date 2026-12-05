"""17-task benchmark dataset definitions and SHA-256 verified frozen loader."""

from __future__ import annotations

import glob
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
FROZEN_DIR = BENCH_DIR / "frozen_datasets"
DATASET_SEED = 2026


def array_hash(data: dict[str, np.ndarray]) -> str:
    """Compute canonical SHA-256 digest over float64 X, y_true, and y_noisy."""
    h = hashlib.sha256()
    for key in ("X", "y_true", "y_noisy"):
        h.update(key.encode())
        h.update(np.ascontiguousarray(data[key], dtype=np.float64).tobytes())
    return h.hexdigest()


def load_synthetic(n_samples: int = 150) -> OrderedDict[str, dict[str, np.ndarray]]:
    """Generate the 15 synthetic benchmark tasks with exact paper seed (2026)."""
    rng = np.random.RandomState(DATASET_SEED)
    low, high = 0.02, 0.5
    out: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def add(name: str, x: np.ndarray, y: np.ndarray, noise: float) -> None:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        out[name] = {
            "X": x_arr,
            "y_true": y_arr,
            "y_noisy": y_arr + rng.normal(0.0, noise, len(y_arr)),
        }

    x = rng.uniform(0.1, 0.9, n_samples)
    add("[Feynman] I.15.3t", x, (x + 0.5) / (1.0 + 0.5 * x), low)
    x = rng.uniform(0.1, 1.2, n_samples)
    add("[Feynman] I.26.2", x, np.sin(x) / 1.5, low)
    x = rng.uniform(0.5, 5.0, n_samples)
    add("[Feynman] I.39.1", x, 1.5 * 1.38e-23 * x, high * 1e-23)
    x = rng.uniform(0.1, 5.0, n_samples)
    add("[Feynman] II.35.21", x, np.tanh(x), low)
    x = rng.uniform(0.1, 3.0, n_samples)
    add("[Feynman] I.12.2", x, 0.3 * x, low)
    x = rng.uniform(-2.0, 2.0, n_samples)
    add("[Feynman] I.12.4", x, -2.5 * x, low)
    x = rng.uniform(0.1, 0.9, n_samples)
    add("[ODE] Logistic Growth", x, x * (1.0 - x), low)
    x = rng.uniform(-2.0, 2.0, n_samples)
    add("[ODE] Van der Pol", x, (1.0 - x * x) * x - x, low)
    x = np.linspace(0.1, 10.0, n_samples)
    add("[ODE] Damped Oscillator", x, np.exp(-0.5 * x) * np.sin(2.0 * x), low)
    x = rng.uniform(0.1, 3.0, n_samples)
    add("[ODE] Lotka-Volterra", x, 0.5 * x, low)
    x = rng.uniform(0.1, 5.0, n_samples)
    exp_relax = 2.5 * np.exp(-1.2 * x)
    # Manuscript SNR=2, defined as std(signal)/std(noise)=2.
    add("[T1] Exp-Relax (High Noise)", x, exp_relax, float(np.std(exp_relax) / 2.0))
    x = rng.uniform(0.1, 2.0, n_samples)
    add("[T1] Nguyen-7", x, np.log(x + 1.0) + np.log(x * x + 1.0), low)
    x = rng.uniform(-2.0, 2.0, n_samples)
    add("[T1] Rational Poly", x, (x**3 + x * x + x) / (x * x + 1.0), low)
    x = rng.uniform(0.1, 5.0, n_samples)
    add("[T2] Relativistic", x, x / np.sqrt(1.0 + (x / 3.0) ** 2), low)
    x = rng.uniform(0.5, 3.0, n_samples)
    add("[T2] Blackbody", x, 1.0 / (x**5 * (np.exp(1.0 / x) - 1.0)), low)
    return out


def _cmsx6(data_root: Path, n_samples: int = 150, specimen: str = "C-82") -> dict[str, np.ndarray]:
    path = data_root / "Creep_of_Single-Crystal_Ni-Based_Superalloy_CMSX-6" / f"Vh5205_{specimen}-Creep.LIS"
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if "[data]" not in text:
        raise ValueError(f"No [data] section in {path}")
    t_raw, strain_raw = [], []
    for line in text.split("[data]", 1)[1].strip().splitlines():
        fields = line.strip().split("\t")
        if len(fields) < 2:
            continue
        try:
            t_raw.append(float(fields[0]))
            strain_raw.append(float(fields[1]))
        except ValueError:
            pass
    t, strain = np.asarray(t_raw), np.asarray(strain_raw)
    _, idx = np.unique(t, return_index=True)
    t, strain = t[idx] / 180.0, strain[idx] / 28.5
    x = np.linspace(t[0], t[-1], n_samples)
    y = np.interp(x, t, strain)
    return {"X": x, "y_true": y, "y_noisy": y}


def _nasa(data_root: Path, n_samples: int = 150) -> dict[str, np.ndarray]:
    import pandas as pd

    folder = data_root / "NASABatteryAging" / "B0005"
    values = []
    for path in sorted(glob.glob(str(folder / "*.csv"))):
        try:
            df = pd.read_csv(path)
            if not {"Time", "Current_load"}.issubset(df.columns):
                continue
            t = df["Time"].to_numpy(float)
            current = df["Current_load"].to_numpy(float)
            capacity = np.sum((np.abs(current[:-1]) + np.abs(current[1:])) * 0.5 * np.diff(t)) / 3600.0
            if 0.3 < capacity < 5.0:
                values.append(capacity)
        except Exception:
            continue
    if len(values) < 20:
        raise RuntimeError(f"NASA B0005 yielded only {len(values)} valid cycles")
    y = np.asarray(values[: min(n_samples, len(values))], dtype=float)
    return {"X": np.arange(1, len(y) + 1) / 100.0, "y_true": y, "y_noisy": y.copy()}


def load_frozen(folder: Path = FROZEN_DIR) -> tuple[OrderedDict[str, dict[str, np.ndarray]], dict]:
    """Read the verified 17-dataset frozen bundle and check SHA-256 digests."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    datasets: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
    for name, entry in manifest.items():
        filename = entry["file"]
        if Path(filename).name != filename:
            raise ValueError("Frozen dataset filename must be a basename")
        with np.load(folder / filename, allow_pickle=False) as stored:
            data = {key: stored[key].copy() for key in ("X", "y_true", "y_noisy")}
        if array_hash(data) != entry["sha256_arrays"]:
            raise ValueError(f"Frozen dataset digest mismatch: {name}")
        if any(len(value) != entry["n_samples"] for value in data.values()):
            raise ValueError(f"Frozen dataset length mismatch: {name}")
        datasets[name] = data
    return datasets, manifest


def load_all(n_samples: int = 150, data_root: Optional[Path] = None) -> OrderedDict[str, dict[str, np.ndarray]]:
    """Load all 17 benchmark tasks.

    Uses synthetic generation for the 15 analytical tasks and loads the two
    real-world series from ``data_root`` if supplied, or from ``FROZEN_DIR``.
    """
    out = load_synthetic(n_samples=n_samples)
    if data_root is not None:
        rng = np.random.RandomState(DATASET_SEED)
        # Advance rng identically to load_synthetic before sampling CMSX-6 noise.
        for _ in range(15):
            rng.uniform(0, 1, n_samples)
            rng.normal(0, 1, n_samples)
        out["[T3] NASA Battery Aging"] = _nasa(data_root, n_samples)
        cmsx = _cmsx6(data_root, n_samples)
        cmsx["y_noisy"] = cmsx["y_true"] + rng.normal(0.0, 0.005, len(cmsx["y_true"]))
        out["[T3] CMSX-6 Creep"] = cmsx
        return out

    frozen, _ = load_frozen(FROZEN_DIR)
    out["[T3] NASA Battery Aging"] = frozen["[T3] NASA Battery Aging"]
    out["[T3] CMSX-6 Creep"] = frozen["[T3] CMSX-6 Creep"]
    return out
