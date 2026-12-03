"""Significance and agreement statistics: paired bootstrap, exact McNemar, Cohen's kappa."""

from __future__ import annotations

from collections import Counter
from math import comb
from typing import Callable, Sequence

import numpy as np


def paired_bootstrap(a: Sequence[float], b: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean,
                     n_boot: int = 10_000, seed: int = 0) -> dict:
    """CI for stat(a) - stat(b), resampling items jointly. a and b are per-item scores on the same items."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have equal length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    return {
        "diff": float(stat(a) - stat(b)),
        "ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
        "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))),
    }


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on the discordant pairs."""
    a, b = np.asarray(a_correct, dtype=bool), np.asarray(b_correct, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}


def cohen_kappa(x: Sequence[str], y: Sequence[str]) -> float:
    if len(x) != len(y) or not x:
        raise ValueError("need two equal-length, non-empty label sequences")
    n = len(x)
    observed = sum(i == j for i, j in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    expected = sum(cx[k] * cy[k] for k in cx.keys() | cy.keys()) / n**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
