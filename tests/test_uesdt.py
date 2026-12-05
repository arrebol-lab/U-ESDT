"""Smoke and protocol-integrity tests for U-ESDT."""

from __future__ import annotations

import numpy as np

from uesdt import UESDTOverlapAdd, UESDTRegressor, fit, fit_overlap_add, window_seed
from benchmarks.datasets import array_hash, load_frozen, load_synthetic


def test_fit_deterministic_and_budget_respecting() -> None:
    t = np.linspace(0.1, 2.0, 60)
    y = 0.5 * t + 0.1
    r1 = fit(t, y, seed=42000, max_nfe=600, max_depth=3)
    r2 = fit(t, y, seed=42000, max_nfe=600, max_depth=3)

    assert r1.observed_nfe <= 600
    assert r1.expression == r2.expression
    assert r1.complexity == r2.complexity
    assert r1.observed_nfe == r2.observed_nfe
    np.testing.assert_allclose(r1.predictions, r2.predictions, rtol=0.0, atol=0.0)


def test_regressor_api_and_autoscale() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(0.5, 5.0, 80)
    # Boltzmann-scale signal (~1e-23) matching [Feynman] I.39.1 scaling regime.
    y = 1.5 * 1.38e-23 * x

    reg = UESDTRegressor(max_nfe=800, max_depth=3, random_state=42000)
    reg.fit(x.reshape(-1, 1), y)

    pred_train = reg.predict(x)
    pred_2d = reg.predict(x.reshape(-1, 1))
    np.testing.assert_allclose(pred_train, reg.predictions_, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(pred_2d, reg.predictions_, rtol=1e-12, atol=0.0)
    assert reg.scale_ < 1e-8
    assert reg.score(x, y) > 0.99


def test_overlap_add_coverage_and_determinism() -> None:
    t = np.linspace(0.0, 4.0, 40)
    y = np.sin(2.0 * t)
    s1 = window_seed(42000, 0)
    s2 = window_seed(42000, 1)
    assert s1 != s2

    ola = UESDTOverlapAdd(window_size=16, overlap=8, nfe_per_window=300, max_depth=3, random_state=42000)
    pred = ola.fit_predict(t, y)
    res = fit_overlap_add(t, y, seed=42000, window_size=16, overlap=8, nfe_per_window=300, max_depth=3)

    assert pred.shape == y.shape
    np.testing.assert_allclose(pred, res.predictions, rtol=0.0, atol=0.0)
    assert len(ola.expressions_) == ola.diagnostics_["windows"]


def test_frozen_datasets_and_synthetic_parity() -> None:
    frozen, manifest = load_frozen()
    assert len(frozen) == 17
    synthetic = load_synthetic(150)
    assert len(synthetic) == 15
    for name, data in synthetic.items():
        assert array_hash(frozen[name]) == manifest[name]["sha256_arrays"]
        for key in ("X", "y_true", "y_noisy"):
            np.testing.assert_allclose(data[key], frozen[name][key], rtol=1e-12, atol=1e-14)
