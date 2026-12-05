"""Overlap-Add sliding-window U-ESDT interface for non-stationary signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .python_engine import fit


@dataclass
class OverlapAddResult:
    predictions: np.ndarray
    expressions: list[str]
    mean_complexity: float
    observed_nfe: int
    diagnostics: dict


def window_seed(seed: int, index: int) -> int:
    """Reproducible 128-bit child seed for a (window index, root seed) pair.

    Combining identities before SeedSequence hashing avoids overlapping seed
    sets when adjacent root seeds are repeated across multiple windows.
    """
    seed, index = int(seed), int(index)
    if seed < 0 or index < 0:
        raise ValueError("root seed and window index must be nonnegative")
    words = np.random.SeedSequence([index, seed]).generate_state(4)
    return sum(int(word) << (32 * offset) for offset, word in enumerate(words))


def fit_overlap_add(t: np.ndarray, y: np.ndarray, seed: int,
                    window_size: int = 16, overlap: int = 8,
                    nfe_per_window: int = 12000, max_depth: int = 4,
                    **fit_kwargs) -> OverlapAddResult:
    """Paper's Hanning-window Overlap-Add transform for non-stationary signals.

    Each local equation receives its own full per-window budget. This interface is
    intentionally separate from the global 20k-NFE benchmark protocol.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y):
        raise ValueError("t and y must be equally sized one-dimensional arrays")
    if not 2 <= window_size <= len(t):
        raise ValueError("window_size must be between 2 and len(t)")
    if not 0 <= overlap < window_size:
        raise ValueError("overlap must satisfy 0 <= overlap < window_size")
    if np.any(np.diff(t) < 0):
        raise ValueError("t must be sorted for Overlap-Add")

    step = window_size - overlap
    starts = list(range(0, len(t) - window_size + 1, step))
    final_start = len(t) - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    # Interior samples of a length-(window_size+2) Hann taper are positive, so
    # boundary observations remain covered before partition-of-unity division.
    taper = np.hanning(window_size + 2)[1:-1]
    numerator = np.zeros_like(y)
    denominator = np.zeros_like(y)
    expressions, complexities, window_records = [], [], []
    observed = 0
    for index, start in enumerate(starts):
        stop = start + window_size
        child_seed = window_seed(seed, index)
        local = fit(
            t[start:stop],
            y[start:stop],
            child_seed,
            max_nfe=nfe_per_window,
            max_depth=max_depth,
            **fit_kwargs,
        )
        numerator[start:stop] += taper * local.predictions
        denominator[start:stop] += taper
        expressions.append(local.expression)
        complexities.append(local.complexity)
        observed += local.observed_nfe
        window_records.append(
            dict(
                start=start,
                stop=stop,
                seed=child_seed,
                root_seed=int(seed),
                window_index=index,
                expression=local.expression,
                complexity=local.complexity,
                observed_nfe=local.observed_nfe,
                predictions=local.predictions.tolist(),
            )
        )
    if np.any(denominator <= 0):
        raise RuntimeError("Overlap-Add left uncovered samples")
    return OverlapAddResult(
        predictions=numerator / denominator,
        expressions=expressions,
        mean_complexity=float(np.mean(complexities)),
        observed_nfe=observed,
        diagnostics={
            "windows": len(starts),
            "window_size": window_size,
            "overlap": overlap,
            "nfe_per_window": nfe_per_window,
            "max_depth": max_depth,
            "window_records": window_records,
            "taper": "interior samples of Hann(window_size+2)",
        },
    )
