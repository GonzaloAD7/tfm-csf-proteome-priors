"""Bootstrap confidence intervals for survival metrics.

Introduced so the predictive baselines can report the C-index with a 95%
interval. Later extensions of this module (e.g. bootstrap for time-dependent
AUC) keep :func:`bootstrap_cindex`'s signature unchanged.

The resampling is at the **subject level**: each bootstrap replicate draws
subjects with replacement, keeping each subject's ``(event, time, risk)``
triple together. This is the standard nonparametric bootstrap for the
concordance index over a fixed set of out-of-fold predictions.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from sksurv.exceptions import NoComparablePairException

from tfm.evaluation.metrics import concordance, make_structured_target


class BootstrapCI(NamedTuple):
    """Point estimate and percentile confidence interval.

    Attributes:
        point: Metric computed on the full (un-resampled) sample.
        low: Lower percentile bound of the bootstrap distribution.
        high: Upper percentile bound of the bootstrap distribution.
    """

    point: float
    low: float
    high: float


def bootstrap_cindex(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 95.0,
) -> BootstrapCI:
    """Bootstrap percentile confidence interval for Harrell's C-index.

    Args:
        y_true: Structured target from
            :func:`tfm.evaluation.metrics.make_structured_target`.
        y_pred: Risk scores (higher = higher hazard), one per subject.
        n_boot: Number of bootstrap replicates.
        seed: Seed for the resampling RNG (``numpy.random.default_rng``).
        ci: Central confidence level in percent (e.g. ``95.0`` → 2.5 / 97.5
            percentiles).

    Returns:
        A :class:`BootstrapCI` with the full-sample point estimate and the
        lower/upper percentile bounds. Bounds are ``NaN`` if no replicate
        yields an admissible pair (degenerate input).

    Raises:
        ValueError: If ``y_true`` and ``y_pred`` differ in length or are empty.
    """
    risk = np.asarray(y_pred, dtype=float)
    n = risk.shape[0]
    if n != len(y_true):
        raise ValueError(
            f"y_true (n={len(y_true)}) and y_pred (n={n}) length mismatch."
        )
    if n == 0:
        raise ValueError("Cannot bootstrap an empty sample.")

    point = concordance(y_true, risk)

    event = np.asarray(y_true["event"])
    time = np.asarray(y_true["time"], dtype=float)
    rng = np.random.default_rng(seed)

    estimates: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_boot = make_structured_target(event[idx], time[idx])
        try:
            estimates.append(concordance(y_boot, risk[idx]))
        except NoComparablePairException:
            # Degenerate replicate (e.g. all-censored draw): skip it rather
            # than poison the percentile estimate with a sentinel value.
            continue

    if not estimates:
        return BootstrapCI(point=point, low=float("nan"), high=float("nan"))

    tail = (100.0 - ci) / 2.0
    low, high = np.percentile(estimates, [tail, 100.0 - tail])
    return BootstrapCI(point=point, low=float(low), high=float(high))
