"""Interval table and survival curves of the interval formulation.

Discrete-time formulation of Kim et al. (2026, arXiv:2601.22259v2), adopted
by ADR-0023 item 6, shared by the three arms that
work on the interval table (``tabpfn_interval``, ``logit_interval``,
``hgb_interval``):

* :func:`interval_boundaries`: the boundaries t_1 < … < t_{K−1} are the
  quantiles k/K of the **train** event times (K = 5: four boundaries).
  :func:`boundary_horizons` gives them for a runner train fold, so that an
  arm can pass it as ``RunnerOptions.survival_times_fn`` and store
  ``surv_<t_k>`` columns;
* :func:`build_interval_table`: one row per patient i and boundary t_k with
  t_k < C_i, label Y_ik = 1(T_i ≤ t_k), and t_k **in years** as column 0
  (:data:`TIME_COLUMN`; ``configs/model/tabpfn.yaml`` § ``time_column``:
  the ``time_first`` subsampling needs it first). A censored patient
  (C_i = T_i) gives rows only before T_i, all with label 0: after that its
  label is missing, never negative. A converter gives rows up to its own
  C_i (the converters' censoring rule, ADR-0023 item 7), with label 1 from T_i on;
  C_i = ∞ is allowed;
* :func:`build_boundary_tables`: the same rows split by boundary, without
  the time column (plan B of ADR-0023 item 9: one classifier per boundary);
* :func:`predict_at`: p̂(x, t) of a model fitted on the pooled table at any
  time t, since t is a feature: at the boundaries, and at 730 and 1,095 days
  (td-AUC and calibration), where it is an interpolation by the model
  between the boundaries it was trained on;
* :func:`survival_from_probs`: Ŝ(t_k | x) = 1 − max_{l ≤ k} p̂(x, t_l)
  (monotone by clipping) and the share of predictions the clip changed,
  which tells whether the classifier uses t_k;
* :func:`risk_from_survival`: r̂(x) = mean_k {1 − Ŝ(t_k | x)}, the risk
  scored with the C-index like every other arm.

The supervised preselection of the configurations with k proteins
(ADR-0023 item 3) is shared by the three interval arms and by the decline
models:

* :func:`univariate_cox`: one Cox model per protein on the **train** fold
  (Breslow ties), fitted for every protein at once by Newton's method, with
  its Wald statistic z_g = β̂_g / SE(β̂_g) (SE from the observed information);
* :func:`preselect_univariate_cox`: the k proteins with the largest |z_g|;
* :func:`interval_rows`: the rows and labels of the interval table without
  its features, for arms that never need the repeated feature matrix (the
  logistic comparator works on one row per patient).

Times are in **days** everywhere (``time``, ``censor_time``, boundaries,
the ``t`` of :func:`predict_at`), as in the cohort and the runner; only the
time feature of the table is in years (days / 365.25), on the scale of the
z-scored proteins.

Implementation choices (ADR-0023 leaves them open): the quantiles are numpy's
default (``method="linear"``) over every train event time, ties included;
boundaries that are not strictly
increasing raise instead of being merged (t_k must keep four distinct values
to be typed numerical by TabPFN); and a row exists only when
t_k < C_i strictly, as ADR-0023 item 6 writes it, so a patient censored exactly
at a boundary gives no row there.

Nothing here reads data or imports ``tabpfn``: the functions take arrays and
any classifier with ``predict_proba``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

from tfm.data.outcomes import DAYS_PER_YEAR
from tfm.models.tabpfn_local import TIME_COLUMN

if TYPE_CHECKING:
    from tfm.training.nested_cv import FoldData

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

N_INTERVALS: int = 5
"""K of the main analysis (ADR-0023 item 6): four boundaries."""

INDEX_COLUMNS: tuple[str, ...] = ("patient", "boundary", "t_days")
"""Columns of the ``index`` frame of an :class:`IntervalTable`."""

PRESELECTION_SIZES: tuple[int, ...] = (250, 500, 1000, 2000)
"""The k of the preselected configurations (ADR-0023 item 3)."""

UNIVARIATE_MAX_ITER: int = 50
"""Newton iterations of :func:`univariate_cox` before a protein is flagged."""

UNIVARIATE_TOL: float = 1e-10
"""Newton stops for a protein once |Δβ| ≤ tol · (1 + |β|)."""

PRESELECTION_COLUMNS: tuple[str, ...] = (
    "protein",
    "beta",
    "se",
    "z",
    "rank",
    "converged",
)
"""Columns of :meth:`UnivariateCox.table` (the stored preselection)."""

__all__ = [
    "DAYS_PER_YEAR",
    "INDEX_COLUMNS",
    "N_INTERVALS",
    "PRESELECTION_COLUMNS",
    "PRESELECTION_SIZES",
    "TIME_COLUMN",
    "UNIVARIATE_MAX_ITER",
    "UNIVARIATE_TOL",
    "IntervalTable",
    "UnivariateCox",
    "boundary_horizons",
    "build_boundary_tables",
    "build_interval_table",
    "interval_boundaries",
    "interval_rows",
    "predict_at",
    "preselect_univariate_cox",
    "risk_from_survival",
    "survival_from_probs",
    "univariate_cox",
    "years_from_days",
]


class IntervalTable(NamedTuple):
    """Rows of the interval table; the three members are aligned by position.

    Attributes:
        X: Features, one row per (patient, boundary): column 0 is
            :data:`TIME_COLUMN` (t_k in years) on the pooled table, absent on
            a per-boundary table; then the input's columns. Default
            ``RangeIndex``.
        y: Labels Y_ik = 1(T_i ≤ t_k), int64 0/1.
        index: ``patient`` (position of the patient in the input), ``boundary``
            (k, 1-based) and ``t_days`` (t_k in days). Map ``patient`` back to
            RIDs with ``X_input.index[index["patient"]]``.
    """

    X: pd.DataFrame
    y: IntArray
    index: pd.DataFrame


# -----------------------------------------------------------------------------
# Boundaries.
# -----------------------------------------------------------------------------


def interval_boundaries(
    train_event_times: npt.ArrayLike, K: int = N_INTERVALS
) -> FloatArray:
    """The quantiles k/K, k = 1 … K − 1, of the train event times.

    Pass the event times of the **train** patients only (T_i with δ_i = 1):
    censored times and every evaluation patient stay out (no leakage: the
    boundaries are a statistic of the train fold).

    Args:
        train_event_times: Days to the event of the train converters.
        K: Number of intervals; K − 1 boundaries.

    Returns:
        The K − 1 boundaries in days, strictly increasing (float64).

    Raises:
        ValueError: If ``K < 2``, there is no event time, a time is not finite
            and positive, or the quantiles are not strictly increasing (heavy
            ties among the event times).
    """
    if isinstance(K, bool) or not isinstance(K, int | np.integer) or K < 2:
        raise ValueError(f"K must be an integer >= 2, got {K!r}.")
    times = np.asarray(train_event_times, dtype=np.float64).ravel()
    if times.size == 0:
        raise ValueError("No train event time: the boundaries are undefined.")
    if not np.isfinite(times).all() or bool((times <= 0).any()):
        raise ValueError("Event times must be finite and positive (days).")
    probs = np.arange(1, int(K), dtype=np.float64) / float(K)
    bounds = np.asarray(np.quantile(times, probs), dtype=np.float64)
    if bool((np.diff(bounds) <= 0).any()):
        raise ValueError(
            f"The {K - 1} boundaries are not strictly increasing ({bounds.tolist()} "
            f"days, from {times.size} event times): too many tied event times."
        )
    return bounds


def boundary_horizons(train: FoldData) -> tuple[float, ...]:
    """Boundaries (K = 5) of a runner train fold, for ``survival_times_fn``.

    A module-level function, as :class:`tfm.training.nested_cv.RunnerOptions`
    requires: the runner calls it with the outer train fold and stores
    ``surv_<t_k>`` columns of the test predictions at the returned horizons.
    Arms can also call it on an inner train fold while tuning.

    Args:
        train: Train fold with outcomes (``time``, ``event``).

    Returns:
        The four boundaries in days.
    """
    if train.time is None or train.event is None:
        raise ValueError("The boundaries need a train fold with outcomes.")
    event = np.asarray(train.event, dtype=bool)
    time_ = np.asarray(train.time, dtype=np.float64)
    return tuple(float(t) for t in interval_boundaries(time_[event], N_INTERVALS))


def _check_boundaries(boundaries: npt.ArrayLike) -> FloatArray:
    bounds = np.asarray(boundaries, dtype=np.float64).ravel()
    if bounds.size == 0:
        raise ValueError("At least one boundary is needed.")
    if not np.isfinite(bounds).all() or bool((bounds <= 0).any()):
        raise ValueError("Boundaries must be finite and positive (days).")
    if bool((np.diff(bounds) <= 0).any()):
        raise ValueError("Boundaries must be strictly increasing.")
    return bounds


def years_from_days(days: npt.ArrayLike) -> FloatArray:
    """Days → years (365.25 days), the unit of the time feature."""
    return np.asarray(days, dtype=np.float64) / DAYS_PER_YEAR


# -----------------------------------------------------------------------------
# Tables.
# -----------------------------------------------------------------------------


def _as_frame(X: Any) -> pd.DataFrame:
    """Features as a frame; numpy inputs get columns ``x0000``, ``x0001``…"""
    if isinstance(X, pd.DataFrame):
        frame = X
    else:
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError(f"X must be two-dimensional, got shape {array.shape}.")
        frame = pd.DataFrame(
            array, columns=[f"x{j:04d}" for j in range(array.shape[1])]
        )
    if TIME_COLUMN in frame.columns:
        raise ValueError(f"X already has a column named {TIME_COLUMN!r}.")
    if not frame.columns.is_unique:
        raise ValueError("X has repeated column names.")
    return frame


def _feature_dtype(frame: pd.DataFrame) -> np.dtype[Any]:
    """Dtype of the time column: the features' float dtype, else float64."""
    dtypes = set(frame.dtypes)
    if len(dtypes) == 1:
        (only,) = dtypes
        if isinstance(only, np.dtype) and np.issubdtype(only, np.floating):
            return only
    return np.dtype(np.float64)


def _repeat_rows(frame: pd.DataFrame, patient: IntArray) -> pd.DataFrame:
    rows = frame.iloc[patient]
    return rows.reset_index(drop=True)


def _with_time(
    frame: pd.DataFrame, patient: IntArray, t_days: FloatArray
) -> pd.DataFrame:
    """Rows ``patient`` of ``frame`` with t (years) prepended as column 0.

    The one place that lays out the pooled table, used both to build it and
    to predict on it, so fit and predict always see the same columns.
    """
    rows = _repeat_rows(frame, patient)
    t_years = years_from_days(t_days).astype(_feature_dtype(frame), copy=False)
    rows.insert(0, TIME_COLUMN, t_years)
    return rows


def _check_outcomes(
    n: int,
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    censor_time: npt.ArrayLike,
) -> tuple[FloatArray, npt.NDArray[np.bool_], FloatArray]:
    time_ = np.asarray(time, dtype=np.float64).ravel()
    event_raw = np.asarray(event).ravel()
    censor = np.asarray(censor_time, dtype=np.float64).ravel()
    for name, array in (("time", time_), ("event", event_raw), ("censor_time", censor)):
        if array.size != n:
            raise ValueError(f"{name} has {array.size} values for {n} patients.")
    if event_raw.dtype != np.bool_:
        values = set(np.unique(event_raw).tolist())
        if not values <= {0, 1}:
            raise ValueError("event must hold 0/1 or booleans.")
    event_ = event_raw.astype(bool)
    if not np.isfinite(time_).all() or bool((time_ < 0).any()):
        raise ValueError("time must be finite and non-negative (days).")
    if bool(np.isnan(censor).any()):
        raise ValueError(
            "censor_time has NaN: load C_i (converter_followup.parquet) first."
        )
    n_before = int((censor[event_] < time_[event_]).sum())
    if n_before:
        raise ValueError(f"{n_before} converters have C_i < T_i.")
    n_moved = int((censor[~event_] != time_[~event_]).sum())
    if n_moved:
        raise ValueError(
            f"{n_moved} censored patients have C_i != T_i: a censored patient is "
            "censored at its own time."
        )
    return time_, event_, censor


def _rows(
    time: FloatArray,
    event: npt.NDArray[np.bool_],
    censor: FloatArray,
    bounds: FloatArray,
) -> tuple[IntArray, IntArray, IntArray]:
    """Patient positions, 0-based boundary positions and labels of the rows.

    Patient-major: all boundaries of patient 0, then patient 1, …
    """
    observed = bounds[None, :] < censor[:, None]
    patient, k = np.nonzero(observed)
    label = event[patient] & (time[patient] <= bounds[k])
    return (
        patient.astype(np.int64),
        k.astype(np.int64),
        label.astype(np.int64),
    )


def build_interval_table(
    X: Any,
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    censor_time: npt.ArrayLike,
    boundaries: npt.ArrayLike,
) -> IntervalTable:
    """Pooled interval table: one row per (i, k) with t_k < C_i.

    Args:
        X: Features of the patients (a frame, e.g. ``FoldData.X``, or a 2-D
            array), one row per patient.
        time: T_i in days (to the event for converters, to censoring for the
            censored).
        event: δ_i.
        censor_time: C_i in days: T_i for the censored, ≥ T_i (or ∞) for
            converters (``FoldData.censor_time``).
        boundaries: t_k in days, strictly increasing (from
            :func:`interval_boundaries` on the same train fold).

    Returns:
        :class:`IntervalTable` with t_k (years) as column 0, rows ordered
        patient by patient and boundary by boundary.

    Raises:
        ValueError: On inconsistent outcomes (a converter with C_i < T_i, a
            censored patient with C_i ≠ T_i, NaN C_i), lengths, boundaries or
            a feature already named :data:`TIME_COLUMN`.
    """
    frame = _as_frame(X)
    bounds = _check_boundaries(boundaries)
    time_, event_, censor = _check_outcomes(len(frame), time, event, censor_time)
    patient, k, label = _rows(time_, event_, censor, bounds)
    t_days = bounds[k]
    index = pd.DataFrame({"patient": patient, "boundary": k + 1, "t_days": t_days})
    return IntervalTable(_with_time(frame, patient, t_days), label, index)


def build_boundary_tables(
    X: Any,
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    censor_time: npt.ArrayLike,
    boundaries: npt.ArrayLike,
) -> list[IntervalTable]:
    """The rows of :func:`build_interval_table` split by boundary, no time column.

    For the per-boundary formulation (ADR-0023 item 9, plan B): table k holds
    the patients with t_k < C_i, label 1(T_i ≤ t_k), and the input columns
    only. Concatenated, they hold the same rows and labels as the pooled
    table.

    Args:
        X: Features, as in :func:`build_interval_table`.
        time: T_i in days.
        event: δ_i.
        censor_time: C_i in days.
        boundaries: t_k in days, strictly increasing.

    Returns:
        One :class:`IntervalTable` per boundary, in boundary order; each
        ``X`` has a default ``RangeIndex`` and its ``index`` the same
        columns as the pooled table's.
    """
    frame = _as_frame(X)
    bounds = _check_boundaries(boundaries)
    time_, event_, censor = _check_outcomes(len(frame), time, event, censor_time)
    patient, k, label = _rows(time_, event_, censor, bounds)
    tables = []
    for position in range(bounds.size):
        keep = k == position
        rows = patient[keep]
        index = pd.DataFrame(
            {
                "patient": rows,
                "boundary": np.full(rows.size, position + 1, dtype=np.int64),
                "t_days": np.full(rows.size, bounds[position]),
            }
        )
        tables.append(IntervalTable(_repeat_rows(frame, rows), label[keep], index))
    return tables


def interval_rows(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    censor_time: npt.ArrayLike,
    boundaries: npt.ArrayLike,
) -> tuple[pd.DataFrame, IntArray]:
    """The rows and labels of :func:`build_interval_table`, without features.

    Same rule, same order and same checks as the pooled table; for an arm
    whose model only needs which patient and boundary each row is (the
    logistic comparator computes one linear predictor per patient instead of
    repeating its proteome on every row).

    Args:
        time: T_i in days.
        event: δ_i.
        censor_time: C_i in days.
        boundaries: t_k in days, strictly increasing.

    Returns:
        ``(index, y)``: the ``index`` frame of an :class:`IntervalTable`
        (``patient``, ``boundary`` 1-based, ``t_days``) and the labels.
    """
    bounds = _check_boundaries(boundaries)
    n = int(np.asarray(time).size)
    time_, event_, censor = _check_outcomes(n, time, event, censor_time)
    patient, k, label = _rows(time_, event_, censor, bounds)
    index = pd.DataFrame({"patient": patient, "boundary": k + 1, "t_days": bounds[k]})
    return index, label


# -----------------------------------------------------------------------------
# Prediction and survival curves.
# -----------------------------------------------------------------------------


def _positive_column(model: Any) -> int:
    classes = getattr(model, "classes_", None)
    if classes is None:
        return 1
    matches = np.flatnonzero(np.asarray(classes) == 1)
    if matches.size != 1:
        raise ValueError(
            f"The model has no class 1 (classes_ = {list(classes)}): it was "
            "fitted on a table without conversions."
        )
    return int(matches[0])


def predict_at(model: Any, X: Any, t: float | npt.ArrayLike) -> FloatArray:
    """p̂(x, t): probability of having converted by day t, for any t.

    The model must have been fitted on a pooled table from
    :func:`build_interval_table` (time column first, same feature columns).
    Every requested time is predicted in one ``predict_proba`` call. Off the
    boundaries the value is the model's own interpolation in t, and it is
    **not** clipped: the monotone curve is :func:`survival_from_probs` on
    the boundaries.

    Args:
        model: Fitted classifier with ``predict_proba`` (and ``classes_``).
        X: Features of the patients (same columns as in the fit, no time).
        t: A time in days, or a 1-D sequence of times in days.

    Returns:
        Shape ``(n,)`` for a scalar ``t``; ``(n, len(t))`` for a sequence,
        column j at ``t[j]``.
    """
    frame = _as_frame(X)
    scalar = np.ndim(t) == 0
    times = np.atleast_1d(np.asarray(t, dtype=np.float64))
    if times.ndim != 1 or times.size == 0:
        raise ValueError("t must be a time or a non-empty 1-D sequence of times.")
    if not np.isfinite(times).all() or bool((times < 0).any()):
        raise ValueError("t must be finite and non-negative (days).")
    n = len(frame)
    patient = np.repeat(np.arange(n, dtype=np.int64), times.size)
    t_days = np.tile(times, n)
    proba = np.asarray(model.predict_proba(_with_time(frame, patient, t_days)))
    if proba.ndim != 2 or proba.shape[0] != n * times.size:
        raise ValueError(f"predict_proba returned shape {proba.shape}.")
    p = proba[:, _positive_column(model)].astype(np.float64).reshape(n, times.size)
    return p[:, 0] if scalar else p


def _check_probs(p: npt.ArrayLike, name: str) -> FloatArray:
    array = np.asarray(p, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(
            f"{name} must have shape (patients, boundaries), got {array.shape}."
        )
    if not np.isfinite(array).all() or bool((array < 0).any() | (array > 1).any()):
        raise ValueError(f"{name} must hold probabilities in [0, 1].")
    return array


def survival_from_probs(p: npt.ArrayLike) -> tuple[FloatArray, float]:
    """Ŝ(t_k | x) = 1 − max_{l ≤ k} p̂(x, t_l), and the share clipped.

    Args:
        p: p̂(x_i, t_k), shape ``(patients, boundaries)``, boundaries in
            increasing order (as :func:`predict_at` returns them).

    Returns:
        ``(S, clip_fraction)``: S non-increasing along each row, and the share
        of the ``patients × boundaries`` predictions that the clip changed
        (the first boundary never changes, so the share is at most
        (K − 2)/(K − 1); same definition as
        :func:`tfm.models.tabpfn_local.clip_fraction`).
    """
    probs = _check_probs(p, "p")
    running = np.maximum.accumulate(probs, axis=1)
    return 1.0 - running, float(np.mean(running > probs))


def risk_from_survival(S: npt.ArrayLike) -> FloatArray:
    """r̂(x) = mean over the boundaries of 1 − Ŝ(t_k | x).

    Args:
        S: Ŝ(t_k | x_i), shape ``(patients, boundaries)``.

    Returns:
        One risk per patient; higher means earlier conversion.
    """
    surv = _check_probs(S, "S")
    return np.asarray(np.mean(1.0 - surv, axis=1), dtype=np.float64)


# -----------------------------------------------------------------------------
# Preselection: univariate Cox per protein.
# -----------------------------------------------------------------------------


class UnivariateCox(NamedTuple):
    """One univariate Cox model per protein, fitted on a train fold.

    Attributes:
        features: Protein columns, in the input's order.
        beta: β̂_g, the log hazard ratio per unit of the protein (per train
            standard deviation on the fold pipeline's z-scored matrix).
        se: Standard error from the observed information at β̂_g; ``inf`` for
            a protein constant on the train fold (zero information).
        z: Wald statistic β̂_g / SE(β̂_g); 0 for a constant protein.
        n_iter: Newton iterations used.
        converged: ``False`` for a protein whose Newton iterations did not
            settle (a monotone likelihood, β̂ → ±∞); its z is that of the last
            iterate and is counted, never dropped.
    """

    features: tuple[str, ...]
    beta: FloatArray
    se: FloatArray
    z: FloatArray
    n_iter: IntArray
    converged: BoolArray

    def ranking(self) -> IntArray:
        """Positions sorted by decreasing |z|; ties go to the earlier column."""
        positions = np.arange(self.z.size, dtype=np.int64)
        return np.lexsort((positions, -np.abs(self.z))).astype(np.int64)

    def top_positions(self, k: int) -> IntArray:
        """Positions of the k largest |z|, in the input's column order."""
        if isinstance(k, bool) or not isinstance(k, int | np.integer):
            raise ValueError(f"k must be an integer, got {k!r}.")
        if not 1 <= int(k) <= self.z.size:
            raise ValueError(f"k must lie in [1, {self.z.size}], got {k}.")
        return np.sort(self.ranking()[: int(k)])

    def top(self, k: int) -> tuple[str, ...]:
        """Names of the k largest |z|, in the input's column order."""
        return tuple(self.features[j] for j in self.top_positions(k))

    def table(self) -> pd.DataFrame:
        """``protein``, ``beta``, ``se``, ``z``, ``rank`` (1 = largest |z|) and
        ``converged``, one row per protein in the input's order (the stored
        preselection of a fold: aggregates of the fit, no patient value)."""
        rank = np.empty(self.z.size, dtype=np.int64)
        rank[self.ranking()] = np.arange(1, self.z.size + 1, dtype=np.int64)
        return pd.DataFrame(
            {
                "protein": list(self.features),
                "beta": self.beta,
                "se": self.se,
                "z": self.z,
                "rank": rank,
                "converged": self.converged,
            }
        )


def _reverse_cumsum(values: FloatArray) -> FloatArray:
    """Σ over the rows at or after each row (rows sorted by increasing time)."""
    return np.asarray(np.cumsum(values[::-1], axis=0)[::-1], dtype=np.float64)


def _cox_statistics(
    x: FloatArray,
    beta: FloatArray,
    sum_event_x: FloatArray,
    first: IntArray,
    deaths: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Log partial likelihood, score and information of p univariate models.

    ``x`` holds the rows sorted by increasing time; ``first`` is the first
    sorted row of each distinct event time and ``deaths`` its number of
    events, so the risk set of that time is rows ``first:`` (Breslow ties).
    exp(βx) is shifted by its column maximum, which cancels in every ratio.
    """
    eta = x * beta[None, :]
    shift = eta.max(axis=0)
    weight = np.exp(eta - shift[None, :])
    s0 = _reverse_cumsum(weight)[first]
    s1 = _reverse_cumsum(weight * x)[first]
    s2 = _reverse_cumsum(weight * x * x)[first]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / s0
        loglik = beta * sum_event_x - deaths @ (np.log(s0) + shift[None, :])
        score = sum_event_x - deaths @ mean
        info = deaths @ (s2 / s0 - mean * mean)
    return (
        np.asarray(loglik, dtype=np.float64),
        np.asarray(score, dtype=np.float64),
        np.asarray(info, dtype=np.float64),
    )


def univariate_cox(
    X: Any,
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    *,
    max_iter: int = UNIVARIATE_MAX_ITER,
    tol: float = UNIVARIATE_TOL,
) -> UnivariateCox:
    """Fit a univariate Cox model for every protein of a train fold at once.

    For each column g, the Breslow partial likelihood of h(t | x) =
    h₀(t) exp(β_g x_g) is maximized by Newton's method from β_g = 0, all
    columns in one vectorized pass, with step halving where a step would
    lower the likelihood (it is concave, so this only guards round-off and
    monotone likelihoods). The Wald statistic uses the observed information
    at β̂_g, as statsmodels' ``PHReg(ties="breslow")`` does (tested).

    Pass the **train** fold only: the statistic is supervised, so it is
    recomputed inside every fold (no leakage).

    Args:
        X: Train proteome (a frame or a 2-D array), one row per patient.
        time: T_i in days.
        event: δ_i.
        max_iter: Newton iterations before a column is flagged.
        tol: Convergence tolerance on the Newton step.

    Returns:
        The :class:`UnivariateCox` of every column.

    Raises:
        ValueError: On non-finite inputs, inconsistent lengths or no event.
    """
    frame = _as_frame(X)
    x_raw = frame.to_numpy(dtype=np.float64)
    n, p = x_raw.shape
    time_ = np.asarray(time, dtype=np.float64).ravel()
    event_ = np.asarray(event).ravel().astype(bool)
    if time_.size != n or event_.size != n:
        raise ValueError(f"time and event must have {n} values (one per row of X).")
    if p == 0 or n == 0:
        raise ValueError("X has no row or no column.")
    if not (np.isfinite(x_raw).all() and np.isfinite(time_).all()):
        raise ValueError("X and time must be finite (impute before preselecting).")
    if not event_.any():
        raise ValueError("No event in the train fold: the Cox models are undefined.")
    if int(max_iter) < 1 or not float(tol) > 0.0:
        raise ValueError("max_iter and tol must be positive.")

    order = np.argsort(time_, kind="mergesort")
    x = np.ascontiguousarray(x_raw[order])
    sorted_time = time_[order]
    sorted_event = event_[order]
    _, first_all = np.unique(sorted_time, return_index=True)
    deaths_all = np.add.reduceat(sorted_event.astype(np.float64), first_all)
    has_death = deaths_all > 0
    first = first_all[has_death].astype(np.int64)
    deaths = deaths_all[has_death]
    sum_event_x = x[sorted_event].sum(axis=0)

    beta = np.zeros(p, dtype=np.float64)
    n_iter = np.zeros(p, dtype=np.int64)
    loglik, score, info = _cox_statistics(x, beta, sum_event_x, first, deaths)
    # A column constant on the train fold has zero information: β = 0, z = 0.
    constant = ~(info > 0.0)
    converged = constant.copy()
    active = np.flatnonzero(~converged)
    for _ in range(int(max_iter)):
        if active.size == 0:
            break
        xa = x[:, active]
        step = score[active] / info[active]
        new = beta[active] + step
        ll_new, sc_new, in_new = _cox_statistics(
            xa, new, sum_event_x[active], first, deaths
        )
        for _ in range(60):
            worse = ~(ll_new >= loglik[active] - 1e-12 * np.abs(loglik[active]))
            if not worse.any():
                break
            step = np.where(worse, step / 2.0, step)
            new = beta[active] + step
            ll_b, sc_b, in_b = _cox_statistics(
                xa[:, worse], new[worse], sum_event_x[active][worse], first, deaths
            )
            ll_new[worse], sc_new[worse], in_new[worse] = ll_b, sc_b, in_b
        beta[active] = new
        loglik[active], score[active], info[active] = ll_new, sc_new, in_new
        n_iter[active] += 1
        settled = np.abs(step) <= float(tol) * (1.0 + np.abs(new))
        settled &= np.isfinite(new) & (in_new > 0.0)
        converged[active[settled]] = True
        broken = ~np.isfinite(new) | ~np.isfinite(ll_new) | ~(in_new > 0.0)
        active = active[~(settled | broken)]

    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(info > 0.0, 1.0 / np.sqrt(info), np.inf)
        z = np.where(info > 0.0, beta * np.sqrt(info), 0.0)
    z = np.where(np.isfinite(z), z, 0.0)
    return UnivariateCox(
        features=tuple(str(c) for c in frame.columns),
        beta=beta,
        se=np.asarray(se, dtype=np.float64),
        z=np.asarray(z, dtype=np.float64),
        n_iter=n_iter,
        converged=np.asarray(converged, dtype=bool),
    )


def preselect_univariate_cox(
    X_train: Any, y_train: np.ndarray, k: int
) -> tuple[str, ...]:
    """The k proteins with the largest |Wald z| of a univariate Cox on train.

    ADR-0023 item 3: z_g = β̂_g / SE(β̂_g), and
    S_k = the k largest |z_g| (ties: the earlier column). A supervised step,
    so the arms call it inside every fold on that fold's train patients.

    Args:
        X_train: Train proteome (a frame, e.g. ``FoldData.X``, or a 2-D array).
        y_train: Structured survival target of the same patients (fields
            ``event`` and ``time``, :func:`tfm.evaluation.metrics.
            make_structured_target`; ``FoldData.y``).
        k: Number of proteins kept.

    Returns:
        The names of the k proteins, in the input's column order (numpy
        inputs: ``x0000``…).
    """
    fit = univariate_cox(X_train, y_train["time"], y_train["event"])
    return fit.top(k)
