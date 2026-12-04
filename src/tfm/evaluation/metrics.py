"""Survival metrics shared by every arm.

This module is the single, tested definition of the metrics the project
reports (ADR-0024 items 3 and 6):

* :func:`concordance` — Harrell's C on one sample (scikit-survival).
* :func:`concordance_counts` — Harrell's concordant and comparable pair
  counts, the building block of the within-fold C.
* :func:`concordance_by_fold` and :func:`within_fold_concordance` — Harrell's
  C per fold and **C_w**, the primary aggregate. Pairs are formed only inside
  each fold, because every fold has its own model and risk scores of
  different folds are not on a common scale.
* :func:`uno_c` — Uno's IPCW C truncated at τ.
* :func:`time_dependent_auc` — Uno's IPCW cumulative/dynamic AUC.
* :func:`brier_ipcw` and :func:`integrated_brier` — Graf's IPCW Brier score
  at one horizon and its trapezoidal mean over a grid of horizons;
  :func:`censor_beyond` lets them score a test fold followed longer than its
  train fold.
* :func:`calibration_at` — calibration at one horizon: groups of predicted
  risk against Kaplan–Meier, plus the calibration intercept and slope.
* :func:`conversion_auc` — the plain ROC AUC of conversion by a horizon,
  censored patients before it excluded (the bridge outcome: conversion
  within 3 years).

Conventions:

* Risk scores: **higher = higher hazard** (``sksurv`` Cox ``predict``).
  Survival predictions are Ŝ(t | x) = P(T > t | x). Times are in days.
* Survival targets are the scikit-survival structured arrays built by
  :func:`make_structured_target` (boolean ``event``, float ``time``).
* Every IPCW weight comes from the Kaplan–Meier of the censoring in the
  **train** fold (``y_train``), never from the scored fold (no leakage).
* Harrell's pairs follow ``sksurv.metrics.concordance_index_censored`` (and R
  ``survival``): (i, j) is comparable if δ_i = 1 and either T_i < T_j, or
  T_i = T_j with δ_j = 0 (a patient censored at the event time is taken to
  outlive it). Two events at the same time are not comparable. Among
  comparable pairs, risks within ``tied_tol`` of each other count one half.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import special, stats
from sklearn.metrics import roc_auc_score
from sksurv.exceptions import NoComparablePairException
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: Risk scores closer than this count as tied (one half), as in scikit-survival.
TIED_TOL: float = 1e-8

#: Clip applied to predicted risks before the logit in :func:`calibration_at`.
_LOGIT_EPS: float = 1e-6
_NEWTON_MAX_ITER: int = 100
_NEWTON_TOL: float = 1e-10


def make_structured_target(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Build the scikit-survival structured target array.

    Args:
        event: Event indicator per subject (1 = event observed, 0 = censored).
            Coerced to boolean.
        time: Time to event or censoring per subject, in days. Coerced to
            float.

    Returns:
        A structured array with fields ``event`` (bool) and ``time`` (float),
        as expected by every ``sksurv`` metric and estimator.
    """
    event_arr = np.asarray(event).astype(bool)
    time_arr = np.asarray(time, dtype=float)
    return np.asarray(Surv.from_arrays(event=event_arr, time=time_arr))


def concordance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Harrell's concordance index (C-index).

    Args:
        y_true: Structured target from :func:`make_structured_target`.
        y_pred: Risk scores (higher = higher hazard), one per subject.

    Returns:
        The C-index in ``[0, 1]`` (0.5 = random ranking).

    Raises:
        sksurv.exceptions.NoComparablePairException: If the sample contains no
            admissible (comparable) pair, e.g. zero events. Callers that
            resample (bootstrap) must catch this.
    """
    result = concordance_index_censored(
        y_true["event"], y_true["time"], np.asarray(y_pred, dtype=float)
    )
    return float(result[0])


def time_dependent_auc(
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    times: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Uno's IPCW cumulative/dynamic AUC at each requested horizon.

    The inverse-probability-of-censoring weights are estimated from the
    censoring distribution of ``y_train`` (the train fold), then applied to
    score ``y_test``. This mirrors the anti-leakage contract of the rest of
    the pipeline: the test fold never contributes to the weighting.

    Horizons that fall outside the follow-up support shared by ``y_train`` and
    ``y_test`` cannot be estimated and are returned as ``NaN`` rather than
    silently clamped or raised. This is expected for the longest horizon
    (48 months) in folds whose maximum observed follow-up is shorter; it is a
    documented limitation, surfaced as ``NaN`` in the results table.

    Args:
        y_train: Structured target for the train fold (supplies the IPCW
            censoring distribution).
        y_test: Structured target for the scored fold.
        y_pred: Risk scores for ``y_test`` (higher = higher hazard).
        times: Evaluation horizons, in the same time unit as the target
            (days).

    Returns:
        A float array of AUC values aligned to ``times``; entries outside the
        estimable range are ``NaN``.
    """
    times_arr = np.asarray(times, dtype=float)
    risk = np.asarray(y_pred, dtype=float)
    out = np.full(times_arr.shape, np.nan, dtype=float)

    lo = max(float(y_test["time"].min()), float(y_train["time"].min()))
    hi = min(float(y_test["time"].max()), float(y_train["time"].max()))

    # Score each horizon independently: cumulative_dynamic_auc estimates the
    # IPCW weights from y_train regardless of the times array, so per-horizon
    # calls give identical values to a single batched call while letting an
    # out-of-range horizon fail in isolation instead of voiding the batch.
    for i, t in enumerate(times_arr):
        if not (lo < t < hi):
            continue
        try:
            auc, _ = cumulative_dynamic_auc(y_train, y_test, risk, np.array([t]))
        except (ValueError, NoComparablePairException):
            continue
        out[i] = float(np.asarray(auc)[0])

    return out


# -----------------------------------------------------------------------------
# Harrell's pairs and the within-fold C
# -----------------------------------------------------------------------------


def _event_array(event: npt.ArrayLike) -> BoolArray:
    """Coerce an event indicator to bool, refusing values other than 0/1."""
    arr = np.asarray(event)
    if arr.dtype != np.bool_:
        if not np.isin(arr, (0, 1)).all():
            raise ValueError("event must contain only 0/1 or booleans.")
        arr = arr.astype(bool)
    return np.asarray(arr, dtype=np.bool_)


def _survival_inputs(
    time: npt.ArrayLike, event: npt.ArrayLike, risk: npt.ArrayLike
) -> tuple[FloatArray, BoolArray, FloatArray]:
    """Validate and coerce (time, event, risk) to aligned 1-D arrays."""
    t = np.asarray(time, dtype=np.float64)
    e = _event_array(event)
    r = np.asarray(risk, dtype=np.float64)
    if t.ndim != 1 or e.ndim != 1 or r.ndim != 1:
        raise ValueError("time, event and risk must be 1-D.")
    if not t.shape == e.shape == r.shape:
        raise ValueError(
            f"length mismatch: time {t.shape[0]}, event {e.shape[0]}, "
            f"risk {r.shape[0]}."
        )
    if not (np.isfinite(t).all() and np.isfinite(r).all()):
        raise ValueError("time and risk must be finite.")
    return t, e, r


def comparable_pairs(time: npt.ArrayLike, event: npt.ArrayLike) -> BoolArray:
    """Matrix of Harrell's comparable pairs.

    Args:
        time: Observed times, one per subject.
        event: Event indicators (1/True = event observed).

    Returns:
        A boolean ``(n, n)`` matrix ``P`` with ``P[i, j]`` true when (i, j) is
        a comparable pair with i the subject who had the earlier event:
        δ_i = 1 and either T_i < T_j, or T_i = T_j with δ_j = 0 (module
        docstring). The diagonal is false.
    """
    t = np.asarray(time, dtype=np.float64)
    e = _event_array(event)
    if t.ndim != 1 or t.shape != e.shape:
        raise ValueError("time and event must be 1-D and of equal length.")
    earlier = t[:, None] < t[None, :]
    tied_with_censored = (t[:, None] == t[None, :]) & ~e[None, :]
    return np.asarray(e[:, None] & (earlier | tied_with_censored), dtype=np.bool_)


def pair_concordance(
    risk: npt.ArrayLike, comparable: BoolArray, tied_tol: float = TIED_TOL
) -> FloatArray:
    """Per-pair concordance score over the comparable pairs.

    Args:
        risk: Risk scores (higher = higher hazard), one per subject.
        comparable: Output of :func:`comparable_pairs` for the same subjects.
        tied_tol: Risks within this distance count as tied.

    Returns:
        A float ``(n, n)`` matrix: 1 if the pair is comparable and concordant
        (η_i > η_j), 0.5 if comparable and tied, 0 otherwise. Its sum is the
        number of concordant pairs and ``comparable.sum()`` the number of
        comparable pairs.
    """
    r = np.asarray(risk, dtype=np.float64)
    if r.ndim != 1 or comparable.shape != (r.shape[0], r.shape[0]):
        raise ValueError("risk must be 1-D and match the comparable matrix.")
    diff = r[:, None] - r[None, :]
    score = np.where(np.abs(diff) <= tied_tol, 0.5, (diff > 0).astype(np.float64))
    return np.asarray(np.where(comparable, score, 0.0), dtype=np.float64)


def concordance_counts(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    risk: npt.ArrayLike,
    tied_tol: float = TIED_TOL,
) -> tuple[float, int]:
    """Concordant and comparable pair counts of Harrell's C.

    Harrell's C is ``n_concordant / n_comparable``; the counts are what the
    within-fold C sums over folds. They equal those of
    ``sksurv.metrics.concordance_index_censored`` (concordant + ½ tied risk,
    and concordant + discordant + tied risk).

    Args:
        time: Observed times, one per subject.
        event: Event indicators (1/True = event observed).
        risk: Risk scores (higher = higher hazard).
        tied_tol: Risks within this distance count as tied (one half).

    Returns:
        ``(n_concordant, n_comparable)``. ``n_concordant`` is a float because
        ties count one half. Both are 0 if no pair is comparable.

    Raises:
        ValueError: If the inputs are not aligned 1-D arrays, contain
            non-finite values, or ``event`` is not 0/1.
    """
    t, e, r = _survival_inputs(time, event, risk)
    comparable = comparable_pairs(t, e)
    n_concordant = float(pair_concordance(r, comparable, tied_tol).sum())
    return n_concordant, int(comparable.sum())


def concordance_by_fold(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    risk: npt.ArrayLike,
    fold_ids: npt.ArrayLike,
    tied_tol: float = TIED_TOL,
) -> pd.DataFrame:
    """Harrell's C of each fold, with its pair counts.

    The per-fold differences d_j of the corrected t
    (:func:`tfm.evaluation.statistical.corrected_resampled_t`) are differences
    of the ``c_harrell`` column of two arms.

    Args:
        time: Observed times, one per prediction.
        event: Event indicators.
        risk: Risk scores (higher = higher hazard).
        fold_ids: Fold label of each prediction, e.g. the outer fold, or a
            ``(repetition, outer fold)`` code when several repetitions are
            stacked.
        tied_tol: Risks within this distance count as tied.

    Returns:
        One row per fold, sorted by label, with columns ``fold``, ``n``,
        ``n_events``, ``n_concordant``, ``n_comparable`` and ``c_harrell``
        (NaN when the fold has no comparable pair).
    """
    t, e, r = _survival_inputs(time, event, risk)
    folds = np.asarray(fold_ids)
    if folds.ndim != 1 or folds.shape != t.shape:
        raise ValueError(f"fold_ids must be 1-D with {t.shape[0]} entries.")
    labels, codes = np.unique(folds, return_inverse=True)
    rows: list[dict[str, object]] = []
    for k, label in enumerate(labels):
        m = codes == k
        n_conc, n_comp = concordance_counts(t[m], e[m], r[m], tied_tol)
        rows.append(
            {
                "fold": label.item() if isinstance(label, np.generic) else label,
                "n": int(m.sum()),
                "n_events": int(e[m].sum()),
                "n_concordant": n_conc,
                "n_comparable": n_comp,
                "c_harrell": n_conc / n_comp if n_comp > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def within_fold_concordance(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    risk: npt.ArrayLike,
    fold_ids: npt.ArrayLike,
    tied_tol: float = TIED_TOL,
) -> float:
    """Within-fold C-index, C_w (ADR-0024 item 3).

    C_w = Σ_k concordant_k / Σ_k comparable_k, where pairs are formed only
    between patients of the same fold k. It equals the mean of the per-fold
    Harrell's C weighted by their numbers of comparable pairs, and it does
    not change under any increasing transformation of one fold's risk scores
    (ADR-0024 item 3).

    Args:
        time: Observed times, one per prediction.
        event: Event indicators.
        risk: Risk scores (higher = higher hazard).
        fold_ids: Fold label of each prediction.
        tied_tol: Risks within this distance count as tied.

    Returns:
        C_w in ``[0, 1]``.

    Raises:
        sksurv.exceptions.NoComparablePairException: If no fold has a
            comparable pair.
    """
    table = concordance_by_fold(time, event, risk, fold_ids, tied_tol)
    n_comparable = int(table["n_comparable"].sum())
    if n_comparable == 0:
        raise NoComparablePairException("No fold has a comparable pair.")
    return float(table["n_concordant"].sum()) / n_comparable


# -----------------------------------------------------------------------------
# IPCW metrics: censoring weights from the train fold
# -----------------------------------------------------------------------------


def uno_c(
    y_train: np.ndarray,
    y_test: np.ndarray,
    risk: npt.ArrayLike,
    tau: float | None,
) -> float:
    """Uno's C-index truncated at τ (Uno et al. 2011).

    Each comparable pair (i, j) with T_i < τ is weighted by Ĝ(T_i)⁻², where Ĝ
    is the Kaplan–Meier of the censoring estimated on ``y_train``. Wraps
    ``sksurv.metrics.concordance_index_ipcw``.

    Args:
        y_train: Structured target of the train fold (supplies Ĝ).
        y_test: Structured target of the scored fold.
        risk: Risk scores for ``y_test`` (higher = higher hazard).
        tau: Truncation time in days; ``None`` uses every pair. Pick it below
            the largest train time, where Ĝ is still positive.

    Returns:
        Uno's C in ``[0, 1]``.

    Raises:
        ValueError: If Ĝ is zero, or undefined, at a test event time below τ
            (τ beyond the train follow-up).
        sksurv.exceptions.NoComparablePairException: If no pair is
            comparable.
    """
    r = np.asarray(risk, dtype=np.float64)
    if r.ndim != 1 or r.shape[0] != len(y_test):
        raise ValueError("risk must be 1-D with one score per y_test row.")
    result = concordance_index_ipcw(y_train, y_test, r, tau=tau)
    return float(result[0])


def brier_ipcw(
    y_train: np.ndarray,
    y_test: np.ndarray,
    surv_at_t: npt.ArrayLike,
    t: float,
) -> float:
    """IPCW Brier score at horizon ``t`` (Graf et al. 1999).

    BS(t) = mean_i [Ŝ(t | x_i)² 1{T_i ≤ t, δ_i = 1} / Ĝ(T_i)
    + (1 − Ŝ(t | x_i))² 1{T_i > t} / Ĝ(t)], with Ĝ the Kaplan–Meier of the
    censoring in ``y_train``. Wraps
    ``sksurv.metrics.brier_score``.

    Args:
        y_train: Structured target of the train fold (supplies Ĝ).
        y_test: Structured target of the scored fold.
        surv_at_t: Predicted Ŝ(t | x) for each ``y_test`` row, in ``[0, 1]``.
        t: Horizon in days, inside ``[min, max)`` of the test times.

    Returns:
        The Brier score at ``t`` (0 is perfect).

    Raises:
        ValueError: If ``surv_at_t`` is misaligned or outside ``[0, 1]``, or
            ``t`` (or a test time) is outside the range scikit-survival can
            weight.
    """
    s = _check_survival_probabilities(surv_at_t, len(y_test), n_times=None)
    _, scores = brier_score(y_train, y_test, s.reshape(-1, 1), [float(t)])
    return float(scores[0])


def integrated_brier(
    y_train: np.ndarray,
    y_test: np.ndarray,
    surv_matrix: npt.ArrayLike,
    times: npt.ArrayLike,
) -> float:
    """Integrated IPCW Brier score over a grid of horizons.

    The trapezoidal integral of :func:`brier_ipcw` over ``times`` divided by
    ``times[-1] − times[0]``, i.e. the mean Brier score over that interval
    (between 0 and 48 months, or over the boundaries t_k for the interval
    models). Wraps
    ``sksurv.metrics.integrated_brier_score``.

    Args:
        y_train: Structured target of the train fold (supplies Ĝ).
        y_test: Structured target of the scored fold.
        surv_matrix: ``(n_test, n_times)`` predicted Ŝ(t | x), one column per
            entry of ``times``.
        times: At least two strictly increasing horizons, in days, inside
            ``[min, max)`` of the test times.

    Returns:
        The integrated Brier score.

    Raises:
        ValueError: If the grid is not strictly increasing or has fewer than
            two points, the matrix is misaligned or outside ``[0, 1]``, or a
            horizon is outside the weighable range.
    """
    grid = np.asarray(times, dtype=np.float64)
    if grid.ndim != 1 or grid.shape[0] < 2 or not np.all(np.diff(grid) > 0):
        # scikit-survival sorts the grid with np.unique, which would silently
        # misalign the columns of surv_matrix: require it sorted here.
        raise ValueError("times must hold at least two strictly increasing values.")
    s = _check_survival_probabilities(surv_matrix, len(y_test), grid.shape[0])
    return float(integrated_brier_score(y_train, y_test, s, grid))


def censor_beyond(y: np.ndarray, limit: float) -> tuple[np.ndarray, int]:
    """Censor at ``limit`` every follow-up that goes beyond it.

    T_i' = min(T_i, limit) and δ_i' = δ_i · 1{T_i ≤ limit}. The IPCW Brier
    score at any horizon t < ``limit`` is unchanged, because it reads each
    patient only through 1{T_i ≤ t, δ_i = 1}, 1{T_i > t} and Ĝ(T_i) for
    T_i ≤ t. Use it with ``limit`` = the largest train time before
    :func:`brier_ipcw` or :func:`integrated_brier` when a test patient was
    followed longer than every train patient: scikit-survival evaluates Ĝ at
    every test time and refuses to extend the train censoring Kaplan–Meier
    beyond its last time, although the score never uses Ĝ there.

    Args:
        y: Structured target (``event``, ``time``).
        limit: The censoring time, in days.

    Returns:
        ``(y_censored, n_changed)``: the new target and how many patients it
        changed.
    """
    time = np.asarray(y["time"], dtype=np.float64)
    event = np.asarray(y["event"], dtype=np.bool_)
    beyond = time > float(limit)
    new = make_structured_target(event & ~beyond, np.minimum(time, float(limit)))
    return new, int(beyond.sum())


def _check_survival_probabilities(
    surv: npt.ArrayLike, n_rows: int, n_times: int | None
) -> FloatArray:
    """Validate predicted survival probabilities (1-D, or 2-D with n_times)."""
    s = np.asarray(surv, dtype=np.float64)
    expected = (n_rows,) if n_times is None else (n_rows, n_times)
    if s.shape != expected:
        raise ValueError(
            f"survival predictions have shape {s.shape}, expected {expected}."
        )
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any():
        raise ValueError("survival predictions must be finite and inside [0, 1].")
    return s


# -----------------------------------------------------------------------------
# Calibration at one horizon
# -----------------------------------------------------------------------------


def _km_at(
    time: FloatArray, event: BoolArray, t: float, level: float
) -> tuple[float, float, float]:
    """Kaplan–Meier Ŝ(t) with its log-log confidence interval (Greenwood)."""
    u = np.unique(time[event & (time <= t)])
    if u.size == 0:
        return 1.0, 1.0, 1.0
    d = (event[None, :] & (time[None, :] == u[:, None])).sum(axis=1).astype(float)
    n = (time[None, :] >= u[:, None]).sum(axis=1).astype(float)
    surv = float(np.prod(1.0 - d / n))
    if surv <= 0.0 or surv >= 1.0:
        return surv, surv, surv
    greenwood = float(np.sum(d / (n * (n - d))))
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    theta = z * np.sqrt(greenwood) / abs(np.log(surv))
    return surv, float(surv ** np.exp(theta)), float(surv ** np.exp(-theta))


def _km_pseudo_risk(time: FloatArray, event: BoolArray, t: float) -> FloatArray:
    """Jackknife pseudo-observations of the Kaplan–Meier risk 1 − Ŝ(t).

    θ_i = n F̂(t) − (n − 1) F̂₋ᵢ(t), with F̂ = 1 − Ŝ the Kaplan–Meier risk and
    F̂₋ᵢ the one without patient i (Andersen and Perme 2010). Without
    censoring before ``t``, θ_i = 1{T_i ≤ t} exactly.
    """
    n = time.shape[0]
    u = np.unique(time[event & (time <= t)])
    if u.size == 0:
        return np.zeros(n, dtype=np.float64)
    at_risk = time[:, None] >= u[None, :]
    has_event = event[:, None] & (time[:, None] == u[None, :])
    d = has_event.sum(axis=0).astype(float)
    r = at_risk.sum(axis=0).astype(float)
    surv_all = float(np.prod(1.0 - d / r))
    d_loo = d[None, :] - has_event
    r_loo = r[None, :] - at_risk
    safe_r = np.where(r_loo > 0, r_loo, 1.0)
    factor = np.where(r_loo > 0, 1.0 - d_loo / safe_r, 1.0)
    surv_loo = factor.prod(axis=1)
    pseudo_surv = n * surv_all - (n - 1) * surv_loo
    return np.asarray(1.0 - pseudo_surv, dtype=np.float64)


def _fit_logit_estimating_equations(
    y: FloatArray, design: FloatArray, offset: FloatArray
) -> FloatArray:
    """Solve Σ x_i (y_i − expit(x_i β + o_i)) = 0 by damped Newton.

    The objective Σ y_i η_i − log(1 + e^η_i) is concave for any real y, so
    pseudo-observations outside ``[0, 1]`` are fine; with y in {0, 1} this is
    ordinary logistic regression.
    """

    def objective(beta: FloatArray) -> float:
        eta = design @ beta + offset
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    beta = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(_NEWTON_MAX_ITER):
        mu = special.expit(design @ beta + offset)
        grad = design.T @ (y - mu)
        hess = (design * (mu * (1.0 - mu))[:, None]).T @ design
        step = np.linalg.solve(hess, grad)
        current = objective(beta)
        scale = 1.0
        while objective(beta + scale * step) < current - 1e-12 and scale > 1e-8:
            scale /= 2.0
        beta = beta + scale * step
        if float(np.max(np.abs(scale * step))) < _NEWTON_TOL:
            return np.asarray(beta, dtype=np.float64)
    raise RuntimeError("Calibration fit did not converge.")


def calibration_at(
    t: float,
    surv_pred: npt.ArrayLike,
    y_test: np.ndarray,
    n_bins: int = 10,
    level: float = 0.95,
) -> pd.DataFrame:
    """Calibration of predicted survival at horizon ``t``.

    Patients are split into ``n_bins`` groups of equal size by predicted risk
    F̂(t | x) = 1 − Ŝ(t | x) (deciles by default; ties are split by input
    order). In each group the mean predicted risk is set against the observed
    risk, 1 − Kaplan–Meier at ``t``, with its log-log Greenwood interval.

    The calibration intercept and slope are those of logistic recalibration
    (Van Calster et al. 2016), with the Kaplan–Meier pseudo-observations of
    the risk at ``t`` (Andersen and Perme 2010) as the outcome, so censoring
    is handled without train-fold weights:

    * **slope** b in logit E[θ_i] = a + b · logit F̂(t | x_i) (ideal 1; below 1
      means predictions too extreme);
    * **intercept** a in logit E[θ_i] = a + logit F̂(t | x_i), slope fixed at
      1 (calibration in the large; ideal 0, positive means risk
      underestimated).

    Without censoring before ``t`` the pseudo-observations are the 0/1
    outcomes, and both values are those of an ordinary logistic regression.

    Args:
        t: Horizon in days, below the largest test time.
        surv_pred: Predicted Ŝ(t | x) per ``y_test`` row, in ``[0, 1]``.
            Absolute probabilities share a scale, so, unlike risk scores,
            predictions of several folds may be pooled here.
        y_test: Structured target of the scored patients.
        n_bins: Number of groups (10 = deciles).
        level: Confidence level of the Kaplan–Meier intervals.

    Returns:
        One row per group with columns ``bin``, ``n``, ``n_events`` (events
        up to ``t``), ``n_at_risk`` (still followed at ``t``), ``pred_risk``,
        ``obs_risk``, ``obs_low`` and ``obs_high``. ``DataFrame.attrs`` holds
        ``t``, ``n``, ``intercept``, ``slope``, ``pred_risk_mean`` and
        ``obs_risk_km`` (Kaplan–Meier risk of all patients at ``t``).
        ``intercept`` and ``slope`` are NaN when undefined (no event by
        ``t``, every patient with the event by ``t``, or, for the slope,
        constant predictions).

    Raises:
        ValueError: If inputs are misaligned or out of range, ``t`` is not
            below the largest test time, or ``n_bins`` is not in ``[1, n]``.
    """
    time = np.asarray(y_test["time"], dtype=np.float64)
    event = np.asarray(y_test["event"], dtype=np.bool_)
    n = time.shape[0]
    surv = _check_survival_probabilities(surv_pred, n, n_times=None)
    if not 0.0 < t < float(time.max()):
        raise ValueError(f"t must lie in (0, {float(time.max())}), got {t}.")
    if not 1 <= n_bins <= n:
        raise ValueError(f"n_bins must lie in [1, {n}], got {n_bins}.")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}.")
    risk = 1.0 - surv

    order = np.argsort(risk, kind="stable")
    rows: list[dict[str, float | int]] = []
    for b, idx in enumerate(np.array_split(order, n_bins)):
        km, low, high = _km_at(time[idx], event[idx], t, level)
        rows.append(
            {
                "bin": b,
                "n": int(idx.size),
                "n_events": int((event[idx] & (time[idx] <= t)).sum()),
                "n_at_risk": int((time[idx] >= t).sum()),
                "pred_risk": float(risk[idx].mean()),
                "obs_risk": 1.0 - km,
                "obs_low": 1.0 - high,
                "obs_high": 1.0 - low,
            }
        )
    table = pd.DataFrame(rows)

    km_all, _, _ = _km_at(time, event, t, level)
    intercept = slope = float("nan")
    if 0.0 < km_all < 1.0:
        pseudo = _km_pseudo_risk(time, event, t)
        lp = special.logit(np.clip(risk, _LOGIT_EPS, 1.0 - _LOGIT_EPS))
        ones = np.ones((n, 1), dtype=np.float64)
        intercept = float(_fit_logit_estimating_equations(pseudo, ones, lp)[0])
        if float(np.ptp(lp)) > 0.0:
            design = np.column_stack([np.ones(n), lp])
            zero = np.zeros(n, dtype=np.float64)
            slope = float(_fit_logit_estimating_equations(pseudo, design, zero)[1])
    table.attrs.update(
        {
            "t": float(t),
            "n": int(n),
            "intercept": intercept,
            "slope": slope,
            "pred_risk_mean": float(risk.mean()),
            "obs_risk_km": 1.0 - km_all,
        }
    )
    return table


# -----------------------------------------------------------------------------
# Bridge outcome: conversion by a fixed horizon
# -----------------------------------------------------------------------------


def conversion_auc(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    score: npt.ArrayLike,
    horizon: float,
) -> tuple[float, int, int]:
    """ROC AUC of conversion by ``horizon``, early-censored patients excluded.

    The bridge outcome (conversion within 3 years, as preregistered):
    y_i = 1 if the patient converts by ``horizon``
    (δ_i = 1 and T_i ≤ horizon) and y_i = 0 if still followed after it
    (T_i > horizon, converted later or censored); a patient censored at or
    before ``horizon`` has no label and is left out. Cases and controls are
    those of the cumulative/dynamic AUC (:func:`time_dependent_auc`), without
    its censoring weights. Wraps ``sklearn.metrics.roc_auc_score`` (ties of
    the score count one half).

    Args:
        time: Days to the event or to censoring.
        event: Event indicators (0/1 or booleans).
        score: Higher = more likely to convert (a risk, or 1 − Ŝ(horizon | x)).
        horizon: The horizon in days (1,095 for the 3-year bridge).

    Returns:
        ``(auc, n_used, n_cases)``.

    Raises:
        ValueError: If the inputs are misaligned or not finite, or the
            patients left hold no case or no control.
    """
    t, e, s = _survival_inputs(time, event, score)
    cases = e & (t <= horizon)
    controls = t > horizon
    keep = cases | controls
    n_cases = int(cases.sum())
    n_controls = int(controls.sum())
    if n_cases == 0 or n_controls == 0:
        raise ValueError(
            f"conversion_auc needs cases and controls: {n_cases} cases, "
            f"{n_controls} controls."
        )
    auc = float(roc_auc_score(cases[keep].astype(int), s[keep]))
    return auc, int(keep.sum()), n_cases
