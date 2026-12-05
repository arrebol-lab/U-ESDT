"""Non-stationary signal decomposition using Overlap-Add (OLA) U-ESDT."""

import math
import sys
from pathlib import Path

import numpy as np

try:
    from uesdt import UESDTOverlapAdd
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from uesdt import UESDTOverlapAdd


def main() -> None:
    # Paper's non-stationary chirp demonstration:
    # y(t) = exp(0.15 * t) * cos(2 * pi * (0.2 * t + 0.05 * t^2))
    t = np.linspace(0.1, 10.0, 300)
    y_true = np.exp(0.15 * t) * np.cos(2.0 * np.pi * (0.2 * t + 0.05 * t * t))
    y_noisy = y_true + np.random.RandomState(42).normal(0.0, 0.15, size=len(t))

    ola = UESDTOverlapAdd(
        window_size=16,
        overlap=8,
        nfe_per_window=12000,
        max_depth=4,
        random_state=42000,
    )
    y_pred = ola.fit_predict(t, y_noisy)

    mse = float(np.mean((y_true - y_pred) ** 2))
    nrmse = math.sqrt(mse) / float(np.ptp(y_true))
    r2 = 1.0 - float(np.sum((y_true - y_pred) ** 2)) / float(np.sum((y_true - np.mean(y_true)) ** 2))

    print(f"Windows evaluated     : {ola.diagnostics_['windows']}")
    print(f"Mean local complexity : {ola.mean_complexity_:.2f}")
    print(f"Total observed NFE    : {ola.observed_nfe_}")
    print(f"Noiseless NRMSE       : {nrmse:.6f}")
    print(f"Noiseless R^2         : {r2:.6f}")
    print("\nSample local window equations:")
    for idx in (0, len(ola.expressions_) // 2, len(ola.expressions_) - 1):
        rec = ola.diagnostics_["window_records"][idx]
        print(f"  Window {idx:02d} [{rec['start']}:{rec['stop']}]: {rec['expression']}")


if __name__ == "__main__":
    main()
