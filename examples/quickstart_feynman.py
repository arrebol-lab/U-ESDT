"""Quick-start example: recovering a closed-form equation from noisy 1D observations."""

import math
import sys
from pathlib import Path

import numpy as np

try:
    from uesdt import UESDTRegressor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from uesdt import UESDTRegressor


def main() -> None:
    # Feynman I.15.3t-style rational expression: y = (t + 0.5) / (1 + 0.5 * t)
    rng = np.random.default_rng(2026)
    t = rng.uniform(0.1, 0.9, 150)
    y_true = (t + 0.5) / (1.0 + 0.5 * t)
    y_noisy = y_true + rng.normal(0.0, 0.02, size=len(t))

    model = UESDTRegressor(max_nfe=20000, max_depth=5, random_state=42000)
    model.fit(t, y_noisy)
    y_pred = model.predict(t)

    mse = float(np.mean((y_true - y_pred) ** 2))
    nrmse = math.sqrt(mse) / float(np.ptp(y_true))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    print(f"Discovered expression : {model.expression_}")
    print(f"Complexity (nodes)    : {model.complexity_}")
    print(f"Observed NFE          : {model.observed_nfe_}")
    print(f"Noiseless NRMSE       : {nrmse:.6f}")
    print(f"Noiseless R^2         : {r2:.6f}")


if __name__ == "__main__":
    main()
