"""Secondary metrics and calibration of every arm.

The preregistered analysis lists, next to the primary C_w, secondary
metrics with no decision rule: Uno's C truncated at τ = 1,461 days, the
time-dependent AUC at 730 and 1,095 days, the integrated Brier score, the
calibration at 1,095 days and, only as a bridge to the literature, the AUC of
conversion within 3 years. This module computes them for one outer
fold at a time from the stored predictions, always with the toolkit of
:mod:`tfm.evaluation.metrics` and with every IPCW weight from the
**train** fold of that fold; nothing is fitted.

* :func:`fold_metrics` — every metric of one outer test fold.
* :func:`admissible_horizons` and :func:`common_grid` — the horizons that an
  IPCW Brier score can weight in a fold (inside ``[min, max)`` of the test
  times and below the largest train time), and those admissible in every
  fold.
* :func:`mean_over_masks` — per fold, the mean over masks of each metric (the
  control masks of H1, the co-expression versions), as for the C-index:
  metrics are averaged, predictions never are.
* :func:`summarize_folds` — mean, median, minimum, maximum and count of each
  metric over the folds.
* :func:`calibration_by_rep` — calibration at one horizon with the
  predictions of the five folds of each repetition together (each patient
  once), since predicted probabilities share an absolute scale.

Markers. Uno's C uses the arm's risk score, as C_w does. The time-dependent
AUC at t uses the arm's predicted probability of converting by t,
1 − Ŝ(t | x) (as preregistered, interval models are evaluated at t by
interpolating p̂(x, t)); the same AUC with the risk score, which the runner
stored in the fold tables, is kept next to it. Both coincide when 1 − Ŝ(t | x)
orders patients as the risk does (a single Cox fit, the interval logistic
regression), and differ for the other interval models and for seed-averaged
Cox arms.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sksurv.exceptions import NoComparablePairException

from tfm.evaluation.metrics import (
    brier_ipcw,
    calibration_at,
    censor_beyond,
    conversion_auc,
    integrated_brier,
    make_structured_target,
    time_dependent_auc,
    uno_c,
)
from tfm.training.nested_cv import surv_column

FloatArray = npt.NDArray[np.float64]

#: Keys of an outer fold.
FOLD_KEYS: tuple[str, str] = ("rep", "outer_fold")
#: Calibration columns of one fold (slope and intercept at the horizon).
CALIBRATION_FOLD_COLUMNS: tuple[str, str] = ("cal_slope_fold", "cal_intercept_fold")


def horizon_label(days: float) -> str:
    """``730.0`` → ``"730"`` (column suffixes)."""
    value = float(days)
    if not np.isfinite(value) or value <= 0 or not value.is_integer():
        raise ValueError(f"A horizon must be a positive whole number of days: {days}.")
    return str(int(value))


@dataclass(frozen=True)
class MetricSettings:
    """Horizons of the secondary metrics (preregistered).

    Attributes:
        uno_tau_days: Truncation of Uno's C (``nested_cv.uno_tau_days``).
        horizons: Horizons of the time-dependent AUC and of the Brier score
            at one time (730 and 1,095 days).
        calibration_days: Horizon of the calibration (1,095 days); one of
            ``horizons``.
        bridge_days: Horizon of the bridge AUC (1,095 days); one of
            ``horizons``.
        n_bins: Groups of predicted risk in the calibration (10 = deciles).
    """

    uno_tau_days: float
    horizons: tuple[float, ...]
    calibration_days: float
    bridge_days: float
    n_bins: int = 10

    def __post_init__(self) -> None:
        if not self.horizons:
            raise ValueError("Need at least one horizon.")
        for days in (*self.horizons, self.uno_tau_days):
            horizon_label(days)
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("Horizons must be distinct.")
        for name, days in (
            ("calibration_days", self.calibration_days),
            ("bridge_days", self.bridge_days),
        ):
            if float(days) not in {float(h) for h in self.horizons}:
                raise ValueError(f"{name} ({days}) must be one of the horizons.")
        if self.n_bins < 1:
            raise ValueError(f"n_bins must be positive, got {self.n_bins}.")

    def metric_columns(self) -> tuple[str, ...]:
        """Columns that :func:`fold_metrics` returns, in table order."""
        cols = ["uno_c"]
        cols += [f"auc_{horizon_label(t)}" for t in self.horizons]
        cols += [f"auc_{horizon_label(t)}_risk" for t in self.horizons]
        cols += [f"brier_{horizon_label(t)}" for t in self.horizons]
        cols += ["ibs_grid", "ibs_boundaries", "bridge_auc"]
        cols += list(CALIBRATION_FOLD_COLUMNS)
        return tuple(cols)


def _nan_on_failure(fn: Any, *args: Any) -> float:
    """``fn(*args)`` as a float, or NaN when the fold cannot estimate it.

    Inputs are validated before this is called, so a ``ValueError`` here
    means the metric is not estimable on the fold (a horizon outside the
    follow-up, Ĝ zero, no comparable pair), as in the runner's fold table.
    """
    try:
        return float(fn(*args))
    except (ValueError, NoComparablePairException):
        return float("nan")


def admissible_horizons(
    candidates: Iterable[float], y_train: np.ndarray, y_test: np.ndarray
) -> tuple[float, ...]:
    """Horizons an IPCW Brier score can weight in one fold.

    A horizon t is admissible if min(T_test) ≤ t < max(T_test) (the range
    ``sksurv.metrics.brier_score`` accepts) and t < max(T_train), where the
    train censoring Kaplan–Meier Ĝ is still defined.

    Returns:
        The admissible candidates, sorted.
    """
    t_test = np.asarray(y_test["time"], dtype=np.float64)
    t_train = np.asarray(y_train["time"], dtype=np.float64)
    lo, hi = float(t_test.min()), float(t_test.max())
    hi_train = float(t_train.max())
    out = sorted(
        float(t) for t in candidates if lo <= float(t) < hi and float(t) < hi_train
    )
    return tuple(out)


def common_grid(
    candidates: Sequence[float], folds: Iterable[tuple[np.ndarray, np.ndarray]]
) -> tuple[float, ...]:
    """The candidate horizons admissible in every fold.

    Args:
        candidates: Horizons with a stored survival probability (days).
        folds: ``(y_train, y_test)`` of every outer fold.

    Raises:
        ValueError: If fewer than two horizons are left.
    """
    keep = {float(t) for t in candidates}
    for y_train, y_test in folds:
        keep &= set(admissible_horizons(candidates, y_train, y_test))
    grid = tuple(sorted(keep))
    if len(grid) < 2:
        raise ValueError(
            f"Only {len(grid)} horizon(s) are admissible in every fold: an "
            "integrated Brier score needs two."
        )
    return grid


def _survival_matrix(surv: pd.DataFrame, times: Sequence[float], n: int) -> FloatArray:
    """The ``surv_<days>`` columns of ``times``, checked (finite, in [0, 1])."""
    columns = [surv_column(t) for t in times]
    missing = [c for c in columns if c not in surv.columns]
    if missing:
        raise ValueError(f"Missing survival columns: {missing}.")
    matrix = surv[columns].to_numpy(dtype=np.float64)
    if matrix.shape != (n, len(columns)):
        raise ValueError(
            f"Survival predictions have shape {matrix.shape}, expected "
            f"{(n, len(columns))}."
        )
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any():
        raise ValueError(
            f"Survival predictions at {list(times)} must be finite and inside [0, 1]."
        )
    return np.asarray(matrix, dtype=np.float64)


def fold_metrics(
    y_train: np.ndarray,
    y_test: np.ndarray,
    risk: npt.ArrayLike,
    surv: pd.DataFrame,
    settings: MetricSettings,
    *,
    grid: Sequence[float] | None = None,
    boundaries: Sequence[float] | None = None,
) -> dict[str, float]:
    """Every secondary metric of one outer test fold.

    Args:
        y_train: Structured target of the outer train fold (supplies Ĝ).
        y_test: Structured target of the outer test fold.
        risk: The arm's risk score per test patient (higher = higher risk).
        surv: ``surv_<days>`` columns aligned to ``y_test`` (Ŝ(t | x)), with at
            least the horizons, plus the grid or the boundaries.
        settings: Horizons.
        grid: Horizons of the integrated Brier over the common grid (Cox
            arms), or ``None``.
        boundaries: This fold's interval boundaries for the integrated Brier
            on the boundary grid (interval arms), or ``None``.

    Returns:
        :meth:`MetricSettings.metric_columns` plus ``bridge_n``,
        ``bridge_cases`` and ``brier_censored`` (test patients censored at
        the last train time for the Brier scores); a metric not computed for
        this arm, or not estimable on the fold, is NaN.

    Raises:
        ValueError: If the inputs are misaligned or a survival column is
            missing, not finite or outside [0, 1].
    """
    n = len(y_test)
    r = np.asarray(risk, dtype=np.float64)
    if r.shape != (n,) or not np.isfinite(r).all():
        raise ValueError(f"risk must hold {n} finite values.")
    horizons = tuple(float(t) for t in settings.horizons)
    at_h = _survival_matrix(surv, horizons, n)
    out: dict[str, float] = {
        "uno_c": _nan_on_failure(uno_c, y_train, y_test, r, settings.uno_tau_days)
    }
    for j, t in enumerate(horizons):
        label = horizon_label(t)
        prob = 1.0 - at_h[:, j]
        out[f"auc_{label}"] = float(time_dependent_auc(y_train, y_test, prob, [t])[0])
        out[f"auc_{label}_risk"] = float(time_dependent_auc(y_train, y_test, r, [t])[0])
    # Brier scores: test follow-up beyond the last train time is censored
    # there, which leaves every score at t below it unchanged (censor_beyond).
    y_brier, n_censored = censor_beyond(y_test, float(np.max(y_train["time"])))
    out["brier_censored"] = float(n_censored)
    for j, t in enumerate(horizons):
        out[f"brier_{horizon_label(t)}"] = _nan_on_failure(
            brier_ipcw, y_train, y_brier, at_h[:, j], t
        )
    nan = float("nan")
    out["ibs_grid"] = nan
    out["ibs_boundaries"] = nan
    if grid is not None:
        g = tuple(float(t) for t in grid)
        out["ibs_grid"] = _nan_on_failure(
            integrated_brier, y_train, y_brier, _survival_matrix(surv, g, n), g
        )
    if boundaries is not None:
        b = tuple(float(t) for t in boundaries)
        out["ibs_boundaries"] = _nan_on_failure(
            integrated_brier, y_train, y_brier, _survival_matrix(surv, b, n), b
        )
    time_ = np.asarray(y_test["time"], dtype=np.float64)
    event = np.asarray(y_test["event"], dtype=np.bool_)
    s_bridge = at_h[:, horizons.index(float(settings.bridge_days))]
    try:
        auc, n_used, n_cases = conversion_auc(
            time_, event, 1.0 - s_bridge, settings.bridge_days
        )
        out["bridge_auc"] = auc
        out["bridge_n"] = float(n_used)
        out["bridge_cases"] = float(n_cases)
    except ValueError:
        out["bridge_auc"] = out["bridge_n"] = out["bridge_cases"] = nan
    s_cal = at_h[:, horizons.index(float(settings.calibration_days))]
    slope = intercept = nan
    try:
        table = calibration_at(
            settings.calibration_days, s_cal, y_test, settings.n_bins
        )
        slope = float(table.attrs["slope"])
        intercept = float(table.attrs["intercept"])
    except ValueError:
        pass
    out["cal_slope_fold"] = slope
    out["cal_intercept_fold"] = intercept
    return out


def mean_over_masks(rows: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Per fold, the mean over masks of each metric.

    A NaN in any mask makes the fold's mean NaN (not estimable), so a mean is
    never taken over a subset of the masks.

    Args:
        rows: One row per (rep, outer_fold, mask_id) with ``columns``.
        columns: Metric columns.

    Returns:
        One row per (rep, outer_fold), sorted, with ``n_masks`` and the means.

    Raises:
        ValueError: If the masks do not cover the same folds.
    """
    counts = rows.groupby(list(FOLD_KEYS))["mask_id"].nunique()
    n_masks = int(rows["mask_id"].nunique())
    if (counts != n_masks).any():
        raise ValueError("The masks do not hold the same folds.")
    grouped = rows.groupby(list(FOLD_KEYS), sort=True)[list(columns)]
    means = grouped.agg(lambda s: float(s.mean()) if s.notna().all() else np.nan)
    means.insert(0, "n_masks", n_masks)
    return means.reset_index()


def summarize_folds(table: pd.DataFrame, columns: Sequence[str]) -> dict[str, float]:
    """Mean, median, minimum, maximum and count over the folds of each metric.

    NaN folds (not estimable) are left out and counted by ``<metric>_n``.
    """
    out: dict[str, float] = {}
    for column in columns:
        values = table[column].to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        out[f"{column}_mean"] = float(finite.mean()) if finite.size else np.nan
        out[f"{column}_median"] = float(np.median(finite)) if finite.size else np.nan
        out[f"{column}_min"] = float(finite.min()) if finite.size else np.nan
        out[f"{column}_max"] = float(finite.max()) if finite.size else np.nan
        out[f"{column}_n"] = float(finite.size)
    return out


def calibration_by_rep(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    t: float,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibration at ``t`` with the five folds of each repetition together.

    Predicted survival probabilities share an absolute scale, so the test
    predictions of the folds of one repetition, where every patient appears
    exactly once, are calibrated together
    (:func:`tfm.evaluation.metrics.calibration_at`).

    Args:
        predictions: Rows of one mask with ``rep``, ``RID`` and ``surv_<t>``.
        labels: Index ``RID`` with ``time`` and ``event``.
        t: Horizon in days.
        n_bins: Groups of predicted risk.

    Returns:
        ``(groups, summary)``: the groups of every repetition (``rep``,
        ``bin``, ``n``, ``n_events``, ``n_at_risk``, ``pred_risk``,
        ``obs_risk``, ``obs_low``, ``obs_high``) and one row per repetition
        (``rep``, ``n``, ``slope``, ``intercept``, ``pred_risk_mean``,
        ``obs_risk_km``).

    Raises:
        ValueError: If a patient appears twice in a repetition or has no
            label.
    """
    column = surv_column(t)
    groups, summary = [], []
    for rep, rows in predictions.groupby("rep", sort=True):
        if rows["RID"].duplicated().any():
            raise ValueError(f"Repetition {rep}: a patient appears twice.")
        n_missing = int((~rows["RID"].isin(labels.index)).sum())
        if n_missing:
            raise ValueError(f"Repetition {rep}: {n_missing} patients have no label.")
        lab = labels.loc[rows["RID"].to_numpy()]
        y = make_structured_target(lab["event"].to_numpy(), lab["time"].to_numpy())
        table = calibration_at(t, rows[column].to_numpy(dtype=np.float64), y, n_bins)
        table.insert(0, "rep", int(rep))
        groups.append(table)
        summary.append(
            {
                "rep": int(rep),
                "n": int(table.attrs["n"]),
                "slope": float(table.attrs["slope"]),
                "intercept": float(table.attrs["intercept"]),
                "pred_risk_mean": float(table.attrs["pred_risk_mean"]),
                "obs_risk_km": float(table.attrs["obs_risk_km"]),
            }
        )
    out_groups = pd.concat(groups, ignore_index=True)
    out_groups.attrs = {}
    return out_groups, pd.DataFrame(summary)
