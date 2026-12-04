"""Comparators of TabPFN on the interval table.

Two arms work on the same rows as ``tabpfn_interval`` (ADR-0023
items 6 and 8), with the same feature
options: the 7,005 proteins of the fold pipeline, or the k ∈ {250, 500,
1,000, 2,000} proteins with the largest univariate Cox |Wald z| on the train
fold (:func:`tfm.models.tabpfn_survival.univariate_cox`). Everything that
depends on outcomes (the boundaries t_k, the preselection, the rows of the
table) is computed on the train fold of each fit, so an inner fit never sees
its validation fold and an outer fit never sees the test fold.

* ``logit_interval`` (:class:`LogitIntervalArm`, the H3 comparator):
  logit p̂(x, t_k) = α_k + βᵀx, an L2 logistic regression with one
  **unpenalized** intercept per boundary and no time column. (feature
  option, C) is chosen on a grid of 5 options × 12 inverse penalties C
  log-spaced from 10⁻⁴ to 10² by the mean inner C-index of r̂.
* ``hgb_interval`` (:class:`HgbIntervalArm`, secondary):
  scikit-learn's ``HistGradientBoostingClassifier`` on the pooled table, with
  t_k (column 0, years) constrained monotone increasing; the feature option,
  the learning rate, the number of leaves and the L2 penalty are searched by
  Optuna (TPE, 20 trials per outer fold) on the mean inner C-index.

Both give Ŝ(t_k | x) = 1 − max_{l ≤ k} p̂(x, t_l) and the risk r̂ of
:func:`tfm.models.tabpfn_survival.risk_from_survival`, and store survival at
the boundaries (the clipped curve) and at 730 and 1,095 days.

**The logistic regression is fitted exactly, not with scikit-learn.**
The usual workaround is scikit-learn's ``lbfgs`` with the
one-hot boundary columns scaled up (e.g. ×100) so that their penalty becomes
negligible. Measured on a synthetic interval table
(180 patients, 2,000 proteins, 718 rows): with ×100 the boundary
intercepts still moved up to 0.16 on the logit scale against the exact
unpenalized solution (C = 10⁻⁴) and the coefficients by 0.1–0.4%; ×1,000
cut that tenfold at small C but needed ~5× the iterations and missed by 0.5
at C = 100, where L-BFGS stopped at its tolerance. So the arm minimizes the
model's own objective,

    C Σ_r ℓ(α_{k_r} + x_{i_r}ᵀβ, y_r) + ½‖β‖²,

scikit-learn's convention for C (tested: with a single boundary it equals
``LogisticRegression(C=C)`` with its unpenalized intercept), with the α_k
free, by scipy's L-BFGS-B, the algorithm of scikit-learn's ``lbfgs``. The
linear predictor is computed once per patient and expanded to its rows, so a
gradient costs one product with the patients × proteins matrix instead of
one with the repeated table (about 4× fewer operations). The 12 values of C
are fitted in increasing order, each from the previous solution (warm
starts; the first from β = 0 and α_k = the logit of the share of positives at
t_k, the exact solution at β = 0), and the refit runs the same path up to the
chosen C, so it reproduces the tuning's computation.

**Survival off the boundaries.** The logistic model
has no time column, so p̂(x, t) between boundaries is defined here as
σ(α̃(t) + xᵀβ), with α̃(t) the linear interpolation in t (days) of the
running maximum of the boundary intercepts, constant before the first and
after the last boundary. Because σ is increasing and xᵀβ is common to every
boundary, σ(max_{l≤k} α_l + xᵀβ) = max_{l≤k} σ(α_l + xᵀβ): at the boundaries
this is exactly the clipped curve, and between them it is monotone in t.
``hgb_interval`` evaluates its own model at t (t_k is a feature,
:func:`tfm.models.tabpfn_survival.predict_at`, unclipped), as TabPFN will;
for a tree ensemble that is a step: t falls in the bin of the boundary on its
side of the midpoint between two boundaries.

Both arms are monotone in t by construction (the logistic one when its
intercepts increase, which the fit summary checks; the boosting one through
its monotonic constraint), so the clip fraction should be 0; it is
still computed and stored.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import optuna
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sksurv.exceptions import NoComparablePairException

from tfm.evaluation.metrics import concordance
from tfm.models.baselines import WarningLog, best_grid_point, score_alpha
from tfm.models.tabpfn_survival import (
    N_INTERVALS,
    PRESELECTION_SIZES,
    TIME_COLUMN,
    UnivariateCox,
    boundary_horizons,
    build_interval_table,
    interval_rows,
    predict_at,
    risk_from_survival,
    survival_from_probs,
    univariate_cox,
)
from tfm.training.nested_cv import FoldData, InnerFold

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

#: Feature option that keeps every protein of the fold pipeline.
ALL_PROTEINS: str = "all"
#: The five feature options (ADR-0023 items 3 and 8), in
#: grid order (ties of the mean inner C go to the earlier option).
FEATURE_OPTIONS: tuple[str, ...] = (ALL_PROTEINS,) + tuple(
    str(k) for k in PRESELECTION_SIZES
)
#: The 12 inverse penalties C of the logistic comparator: log-spaced from
#: 10⁻⁴ to 10² (preregistered), fitted and searched in this order.
LOGIT_INVERSE_PENALTIES: tuple[float, ...] = tuple(
    float(c) for c in np.logspace(-4.0, 2.0, 12)
)
#: Tolerance on scipy's projected gradient (the objective is divided by the
#: number of rows, as scikit-learn does) and iteration cap of L-BFGS-B.
LOGIT_TOL: float = 1e-6
LOGIT_MAX_ITER: int = 10_000
#: Optuna search space of ``hgb_interval`` (ADR-0023 item 8).
HGB_LEARNING_RATE: tuple[float, float] = (0.01, 0.3)
HGB_MAX_LEAF_NODES: tuple[int, ...] = (7, 15, 31)
HGB_L2_REGULARIZATION: tuple[float, float] = (1e-3, 10.0)
HGB_N_TRIALS: int = 20

__all__ = [
    "ALL_PROTEINS",
    "FEATURE_OPTIONS",
    "HGB_L2_REGULARIZATION",
    "HGB_LEARNING_RATE",
    "HGB_MAX_LEAF_NODES",
    "HGB_N_TRIALS",
    "LOGIT_INVERSE_PENALTIES",
    "LOGIT_MAX_ITER",
    "LOGIT_TOL",
    "HgbIntervalArm",
    "HgbIntervalFit",
    "HgbIntervalSettings",
    "IntervalFold",
    "LogitIntervalArm",
    "LogitIntervalFit",
    "LogitIntervalSettings",
    "LogitSolution",
    "fit_interval_logit_path",
    "logit_probabilities_at",
    "normalize_feature_options",
    "option_size",
    "prepare_interval_fold",
]


# -----------------------------------------------------------------------------
# Feature options and the outcome-dependent pieces of a train fold.
# -----------------------------------------------------------------------------


def normalize_feature_options(options: Sequence[Any]) -> tuple[str, ...]:
    """Feature options as strings: ``"all"`` or the number k (``"250"``).

    Args:
        options: Values from a config (``all``, integers or their strings).

    Returns:
        The options, in the given order.

    Raises:
        ValueError: On an empty or repeated list, or an option that is neither
            ``"all"`` nor a positive integer.
    """
    normalized: list[str] = []
    for option in options:
        text = str(option).strip().lower()
        if text != ALL_PROTEINS:
            if not text.isdigit() or int(text) < 1:
                raise ValueError(f"Unknown feature option {option!r}.")
            text = str(int(text))
        normalized.append(text)
    if not normalized:
        raise ValueError("The list of feature options is empty.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("A feature option is repeated.")
    return tuple(normalized)


def option_size(option: str) -> int | None:
    """k of a preselected option, ``None`` for every protein."""
    return None if option == ALL_PROTEINS else int(option)


@dataclass(frozen=True)
class IntervalFold:
    """What every interval arm derives from the outcomes of one train fold.

    Attributes:
        boundaries: t_1 < … < t_{K−1} in days (quantiles of the train event
            times, :func:`tfm.models.tabpfn_survival.boundary_horizons`).
        preselection: Univariate Cox of every protein on the train fold.
        patient: Patient position of every row of the interval table.
        boundary: 0-based boundary of every row.
        y: Label of every row, 1(T_i ≤ t_k).
    """

    boundaries: FloatArray
    preselection: UnivariateCox
    patient: IntArray
    boundary: IntArray
    y: IntArray

    def positions(self, option: str) -> IntArray:
        """Column positions of a feature option, in the matrix's order."""
        k = option_size(option)
        if k is None:
            return np.arange(len(self.preselection.features), dtype=np.int64)
        return self.preselection.top_positions(k)

    @property
    def n_rows(self) -> int:
        """Rows of the interval table."""
        return int(self.y.size)


def _proteome(fold: FoldData, where: str) -> pd.DataFrame:
    if fold.X is None:
        raise ValueError(f"{where}: the fold carries no proteome.")
    return fold.X


def prepare_interval_fold(train: FoldData) -> IntervalFold:
    """Boundaries, preselection and table rows of a train fold.

    Args:
        train: An outer or inner train fold, with outcomes and C_i.

    Returns:
        The :class:`IntervalFold`.

    Raises:
        ValueError: If the fold has no proteome or no outcomes, or C_i is
            missing (the table needs it).
    """
    X = _proteome(train, "interval arm")
    if train.time is None or train.event is None or train.censor_time is None:
        raise ValueError("The interval table needs a train fold with outcomes.")
    boundaries = np.asarray(boundary_horizons(train), dtype=np.float64)
    preselection = univariate_cox(X, train.time, train.event)
    index, y = interval_rows(train.time, train.event, train.censor_time, boundaries)
    return IntervalFold(
        boundaries=boundaries,
        preselection=preselection,
        patient=index["patient"].to_numpy(dtype=np.int64),
        boundary=(index["boundary"].to_numpy(dtype=np.int64) - 1),
        y=np.asarray(y, dtype=np.int64),
    )


def _check_columns(X: pd.DataFrame, columns: tuple[str, ...], where: str) -> None:
    if tuple(str(c) for c in X.columns) != columns:
        raise ValueError(
            f"{where}: the proteome columns differ from those of the train fold "
            f"({X.shape[1]} columns against {len(columns)})."
        )


def _c_index(fold: FoldData, risk: FloatArray) -> float:
    try:
        return concordance(fold.y, risk)
    except NoComparablePairException:
        return float("nan")


def _boundary_matches(
    boundaries: FloatArray, times: Sequence[float]
) -> list[int | None]:
    """For each requested time, the boundary it equals (to 1e-6 days)."""
    matches: list[int | None] = []
    for t in times:
        close = np.flatnonzero(np.abs(boundaries - float(t)) <= 1e-6)
        matches.append(int(close[0]) if close.size else None)
    return matches


# -----------------------------------------------------------------------------
# The logistic comparator: exact L2 fit with free boundary intercepts.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class LogitSolution:
    """One point of a fitted path of the interval logistic regression.

    Attributes:
        C: Inverse penalty.
        intercepts: α_k, one per boundary (unpenalized).
        coef: β, one per feature.
        n_iter: L-BFGS-B iterations.
        converged: scipy's ``success`` flag.
        message: scipy's stopping message.
        objective: Final value of the objective divided by the rows.
    """

    C: float
    intercepts: FloatArray
    coef: FloatArray
    n_iter: int
    converged: bool
    message: str
    objective: float

    def linear_predictor(self, x: FloatArray) -> FloatArray:
        """xᵀβ of each patient."""
        return np.asarray(x @ self.coef, dtype=np.float64)

    def boundary_probs(self, x: FloatArray) -> FloatArray:
        """p̂(x, t_k) = σ(α_k + xᵀβ), shape ``(patients, boundaries)``."""
        eta = self.linear_predictor(x)
        return np.asarray(expit(self.intercepts[None, :] + eta[:, None]))


def _logit_objective(
    theta: FloatArray,
    x: FloatArray,
    patient: IntArray,
    boundary: IntArray,
    y: FloatArray,
    n_boundaries: int,
    penalty: float,
) -> tuple[float, FloatArray]:
    """Objective / rows and its gradient; ``penalty`` = 1 / (C · rows)."""
    alpha = theta[:n_boundaries]
    beta = theta[n_boundaries:]
    n_rows = y.size
    z = alpha[boundary] + (x @ beta)[patient]
    loss = float(np.sum(np.logaddexp(0.0, z) - y * z)) / n_rows
    residual = (expit(z) - y) / n_rows
    grad_alpha = np.bincount(boundary, weights=residual, minlength=n_boundaries)
    per_patient = np.bincount(patient, weights=residual, minlength=x.shape[0])
    grad_beta = x.T @ per_patient + penalty * beta
    value = loss + 0.5 * penalty * float(beta @ beta)
    return value, np.concatenate([grad_alpha, grad_beta])


def fit_interval_logit_path(
    x: npt.ArrayLike,
    patient: npt.ArrayLike,
    boundary: npt.ArrayLike,
    y: npt.ArrayLike,
    inverse_penalties: Sequence[float],
    *,
    n_boundaries: int | None = None,
    max_iter: int = LOGIT_MAX_ITER,
    tol: float = LOGIT_TOL,
) -> list[LogitSolution]:
    """Fit logit p̂ = α_k + xᵀβ along a path of C, intercepts unpenalized.

    Minimizes C Σ_r ℓ_r + ½‖β‖² (divided by the number of rows, which does not
    move the minimum) for each C in the given order, each from the previous
    solution. The first starts at β = 0 and α_k = logit of the share of
    positive rows at boundary k.

    Args:
        x: Features of the patients (patients × features), float64.
        patient: Patient position of every row.
        boundary: 0-based boundary of every row.
        y: Label of every row (0/1).
        inverse_penalties: The C of the path, in fitting order.
        n_boundaries: Number of boundaries (default: largest boundary + 1).
        max_iter: L-BFGS-B iterations per C.
        tol: L-BFGS-B tolerance on the projected gradient.

    Returns:
        One :class:`LogitSolution` per C, in the given order.

    Raises:
        ValueError: On inconsistent inputs, or a boundary whose rows are all
            0 or all 1 (its intercept would have no finite optimum).
    """
    xs = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    rows_patient = np.asarray(patient, dtype=np.int64).ravel()
    rows_boundary = np.asarray(boundary, dtype=np.int64).ravel()
    labels = np.asarray(y, dtype=np.float64).ravel()
    if xs.ndim != 2:
        raise ValueError("x must be patients × features.")
    if not (rows_patient.size == rows_boundary.size == labels.size > 0):
        raise ValueError("patient, boundary and y must be aligned and non-empty.")
    if not np.isfinite(xs).all():
        raise ValueError("x must be finite.")
    if rows_patient.min() < 0 or rows_patient.max() >= xs.shape[0]:
        raise ValueError("A row points to a patient outside x.")
    if not set(np.unique(labels).tolist()) <= {0.0, 1.0}:
        raise ValueError("y must hold 0/1 labels.")
    n_b = int(rows_boundary.max()) + 1 if n_boundaries is None else int(n_boundaries)
    if rows_boundary.min() < 0 or rows_boundary.max() >= n_b:
        raise ValueError("A row points to a boundary outside [0, n_boundaries).")
    counts = np.bincount(rows_boundary, minlength=n_b).astype(np.float64)
    positives = np.bincount(rows_boundary, weights=labels, minlength=n_b)
    if bool(((positives <= 0) | (positives >= counts)).any()):
        raise ValueError(
            "A boundary has rows of a single class: its intercept has no finite "
            "optimum."
        )
    penalties = [float(c) for c in inverse_penalties]
    if not penalties or any(not (c > 0.0 and math.isfinite(c)) for c in penalties):
        raise ValueError("Inverse penalties must be positive and finite.")
    if int(max_iter) < 1 or not float(tol) > 0.0:
        raise ValueError("max_iter and tol must be positive.")

    theta = np.concatenate([logit(positives / counts), np.zeros(xs.shape[1])])
    solutions: list[LogitSolution] = []
    for c in penalties:
        result = minimize(
            _logit_objective,
            theta,
            args=(
                xs,
                rows_patient,
                rows_boundary,
                labels,
                n_b,
                1.0 / (c * labels.size),
            ),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": int(max_iter),
                "maxls": 50,
                "gtol": float(tol),
                "ftol": 64.0 * np.finfo(np.float64).eps,
            },
        )
        theta = np.asarray(result.x, dtype=np.float64)
        solutions.append(
            LogitSolution(
                C=c,
                intercepts=theta[:n_b].copy(),
                coef=theta[n_b:].copy(),
                n_iter=int(result.nit),
                converged=bool(result.success),
                message=str(result.message),
                objective=float(result.fun),
            )
        )
    return solutions


def logit_probabilities_at(
    boundaries: npt.ArrayLike,
    intercepts: npt.ArrayLike,
    linear_predictor: npt.ArrayLike,
    times: npt.ArrayLike,
) -> FloatArray:
    """p̂(x, t) of the interval logistic regression at any times (days).

    σ(α̃(t) + xᵀβ), with α̃ the linear interpolation in t of the running
    maximum of the boundary intercepts, held constant outside the first and
    last boundary (module docstring). At a boundary this equals the clipped
    probability max_{l≤k} σ(α_l + xᵀβ).

    Args:
        boundaries: t_k in days, increasing.
        intercepts: α_k, one per boundary.
        linear_predictor: xᵀβ of each patient.
        times: Times in days.

    Returns:
        Shape ``(patients, times)``.
    """
    bounds = np.asarray(boundaries, dtype=np.float64)
    running = np.maximum.accumulate(np.asarray(intercepts, dtype=np.float64))
    if running.shape != bounds.shape:
        raise ValueError("One intercept per boundary is needed.")
    alpha_t = np.interp(np.asarray(times, dtype=np.float64), bounds, running)
    eta = np.asarray(linear_predictor, dtype=np.float64)
    return np.asarray(expit(alpha_t[None, :] + eta[:, None]), dtype=np.float64)


@dataclass(frozen=True)
class LogitIntervalSettings:
    """Search space and solver settings of ``logit_interval``.

    Attributes:
        feature_options: Feature options in grid order.
        inverse_penalties: The C of the grid, in fitting order (increasing:
            ties of the mean inner C go to the more penalized model).
        max_iter: L-BFGS-B iterations per C.
        tol: L-BFGS-B tolerance on the projected gradient.
    """

    feature_options: tuple[str, ...] = FEATURE_OPTIONS
    inverse_penalties: tuple[float, ...] = LOGIT_INVERSE_PENALTIES
    max_iter: int = LOGIT_MAX_ITER
    tol: float = LOGIT_TOL

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "feature_options", normalize_feature_options(self.feature_options)
        )
        penalties = tuple(float(c) for c in self.inverse_penalties)
        object.__setattr__(self, "inverse_penalties", penalties)
        if not penalties or any(not (c > 0.0 and math.isfinite(c)) for c in penalties):
            raise ValueError("Inverse penalties must be positive and finite.")
        if any(b <= a for a, b in zip(penalties, penalties[1:], strict=False)):
            raise ValueError("Inverse penalties must be strictly increasing.")
        if int(self.max_iter) < 1 or not float(self.tol) > 0.0:
            raise ValueError("max_iter and tol must be positive.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity in the store)."""
        return {
            "feature_options": list(self.feature_options),
            "inverse_penalties": list(self.inverse_penalties),
            "max_iter": int(self.max_iter),
            "tol": float(self.tol),
        }

    @classmethod
    def from_config(
        cls, block: Mapping[str, Any], feature_options: Sequence[Any]
    ) -> LogitIntervalSettings:
        """Settings from ``interval.logit`` and ``interval.feature_options``."""
        penalties = np.logspace(
            float(block["log10_c_min"]), float(block["log10_c_max"]), int(block["n_c"])
        )
        return cls(
            feature_options=normalize_feature_options(feature_options),
            inverse_penalties=tuple(float(c) for c in penalties),
            max_iter=int(block.get("max_iter", LOGIT_MAX_ITER)),
            tol=float(block.get("tol", LOGIT_TOL)),
        )


@dataclass(frozen=True)
class LogitIntervalFit:
    """The interval logistic regression of one fit.

    Attributes:
        option: Feature option (``"all"`` or k).
        columns: Columns of the train matrix (the test fold must match).
        features: Columns used, in the matrix's order.
        boundaries: t_k in days of the train fold.
        solution: The fitted point (C, α_k, β).
        c_index: Position of C in the grid.
        preselection: Univariate Cox of the train fold.
        n_rows: Rows of the train interval table.
        n_positive: Of which with label 1.
        train_clip_fraction: Share of the train patients × boundaries changed
            by the monotone clip (0 when the intercepts increase).
        path_not_converged: Points of the refitted path (up to the chosen C)
            where L-BFGS-B did not report success.
        train_lp_sd: Standard deviation of xᵀβ over the train patients.
    """

    option: str
    columns: tuple[str, ...]
    features: tuple[str, ...]
    boundaries: FloatArray
    solution: LogitSolution
    c_index: int
    preselection: UnivariateCox
    n_rows: int
    n_positive: int
    train_clip_fraction: float
    path_not_converged: int
    train_lp_sd: float

    def _x(self, X: pd.DataFrame) -> FloatArray:
        _check_columns(X, self.columns, "logit_interval")
        return np.asarray(X.loc[:, list(self.features)].to_numpy(np.float64))

    def linear_predictor(self, X: pd.DataFrame) -> FloatArray:
        """xᵀβ of each patient of ``X`` (a fold-pipeline matrix)."""
        return self.solution.linear_predictor(self._x(X))

    def survival(self, X: pd.DataFrame) -> tuple[FloatArray, float]:
        """Clipped Ŝ(t_k | x) at the boundaries, and the clip fraction."""
        return survival_from_probs(self.solution.boundary_probs(self._x(X)))

    def survival_at(self, X: pd.DataFrame, times: Sequence[float]) -> FloatArray:
        """Ŝ(t | x) at any times: 1 − :func:`logit_probabilities_at`."""
        p = logit_probabilities_at(
            self.boundaries, self.solution.intercepts, self.linear_predictor(X), times
        )
        return np.asarray(1.0 - p, dtype=np.float64)

    def coefficients(self) -> pd.DataFrame:
        """``protein`` and ``coef`` (per train sd) of every feature used."""
        return pd.DataFrame(
            {"protein": list(self.features), "coef": self.solution.coef}
        )

    def summary(self) -> pd.DataFrame:
        """One row with the fitted state of the fold (aggregates only)."""
        row: dict[str, Any] = {
            "features": self.option,
            "n_features": len(self.features),
            "C": self.solution.C,
            "c_index": self.c_index,
            "n_rows": self.n_rows,
            "n_positive": self.n_positive,
            "n_iter": self.solution.n_iter,
            "converged": self.solution.converged,
            "path_not_converged": self.path_not_converged,
            "intercepts_increasing": bool(
                np.all(np.diff(self.solution.intercepts) > 0)
            ),
            "train_clip_fraction": self.train_clip_fraction,
            "train_lp_sd": self.train_lp_sd,
            "coef_l2_norm": float(np.linalg.norm(self.solution.coef)),
            "preselection_not_converged": int((~self.preselection.converged).sum()),
        }
        for k, (t, a) in enumerate(
            zip(self.boundaries, self.solution.intercepts, strict=True), start=1
        ):
            row[f"t{k}_days"] = float(t)
            row[f"alpha{k}"] = float(a)
        return pd.DataFrame([row])


class LogitIntervalArm:
    """L2 logistic regression on the interval table (``logit_interval``).

    In each outer fold, for every inner fold: boundaries, preselection and
    table rows from the inner train fold; for every feature option, the path
    of 12 C fitted on the inner train rows; every point scored by the C-index
    of r̂ on the inner validation fold. (option, C) is chosen by the mean
    inner C (:func:`tfm.models.baselines.best_grid_point`: ties go to the
    earlier option, then the smaller C; nothing scored → the first point),
    and the model is refitted on the outer train fold along the path up to
    the chosen C. Deterministic: no seeds, no masks, no clinical covariate.

    Args:
        settings: Grid and solver settings.
        name: Store name of the arm.
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        settings: LogitIntervalSettings | None = None,
        *,
        name: str = "logit_interval",
    ) -> None:
        self.settings = LogitIntervalSettings() if settings is None else settings
        self.name: str = name
        self.config: dict[str, Any] = {
            "model": "interval_logistic_l2",
            "selection": "mean_inner_c",
            "intervals": N_INTERVALS,
            "boundary_intercepts": "unpenalized_exact",
            "solver": "scipy_lbfgsb_warm_path",
            "preselection": "univariate_cox_wald_breslow",
            "survival_off_boundaries": "interpolated_running_max_intercepts",
            "scipy_version": str(scipy.__version__),
            **self.settings.as_config(),
        }

    def _path(
        self, fold: IntervalFold, x: FloatArray, n_points: int | None = None
    ) -> list[LogitSolution]:
        penalties = self.settings.inverse_penalties
        if n_points is not None:
            penalties = penalties[:n_points]
        return fit_interval_logit_path(
            x,
            fold.patient,
            fold.boundary,
            fold.y,
            penalties,
            n_boundaries=fold.boundaries.size,
            max_iter=int(self.settings.max_iter),
            tol=float(self.settings.tol),
        )

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Choose (feature option, C) by the mean inner validation C-index.

        Args:
            train: The outer train fold (unused: everything is fitted on the
                inner train folds).
            inner_folds: Its inner splits, each preprocessed on inner train.
            rng: Unused (deterministic grid).

        Returns:
            ``features`` and ``C`` (the choice) with ``c_index``;
            ``inner_c`` (option → mean inner C of each C, ``None`` where no
            inner fold was scored); ``n_inner_scored`` at the chosen point;
            ``n_inner_failed`` (NaN cells of the option × C × inner grid);
            ``not_converged`` (inner fits without L-BFGS-B success);
            ``max_iter_inner``; ``max_clip_fraction`` (inner validation).
        """
        del train, rng
        options = self.settings.feature_options
        penalties = self.settings.inverse_penalties
        grid = np.full((len(options), len(inner_folds), len(penalties)), np.nan)
        not_converged = 0
        max_iter_seen = 0
        max_clip = 0.0
        for j, inner in enumerate(inner_folds):
            try:
                fold = prepare_interval_fold(inner.train)
            except ValueError:
                continue
            x_train = _proteome(inner.train, "logit_interval tune").to_numpy(np.float64)
            x_val = _proteome(inner.val, "logit_interval tune").to_numpy(np.float64)
            for o, option in enumerate(options):
                columns = fold.positions(option)
                try:
                    path = self._path(fold, x_train[:, columns])
                except ValueError:
                    continue
                for c, solution in enumerate(path):
                    not_converged += int(not solution.converged)
                    max_iter_seen = max(max_iter_seen, solution.n_iter)
                    surv, clip = survival_from_probs(
                        solution.boundary_probs(x_val[:, columns])
                    )
                    max_clip = max(max_clip, clip)
                    grid[o, j, c] = _c_index(inner.val, risk_from_survival(surv))
        mean_c: dict[float, list[float]] = {}
        for o in range(len(options)):
            mean_c[float(o)] = [
                score_alpha(penalties[c], grid[o, :, c].tolist()).mean_cindex
                for c in range(len(penalties))
            ]
        choice = best_grid_point([float(o) for o in range(len(options))], mean_c)
        o_best = int(choice.l1_ratio)
        c_best = int(choice.alpha_index)
        return {
            "features": options[o_best],
            "C": float(penalties[c_best]),
            "c_index": c_best,
            "inner_c": {
                options[o]: [
                    None if np.isnan(v) else float(v) for v in mean_c[float(o)]
                ]
                for o in range(len(options))
            },
            "n_inner_scored": int(np.isfinite(grid[o_best, :, c_best]).sum()),
            "n_inner_failed": int(np.isnan(grid).sum()),
            "not_converged": int(not_converged),
            "max_iter_inner": int(max_iter_seen),
            "max_clip_fraction": float(max_clip),
        }

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> LogitIntervalFit:
        """Refit on ``train`` along the path up to the chosen C.

        ``seed`` is unused. ``train`` is the outer train fold, or an inner
        train fold for the stored inner predictions (its own boundaries and
        preselection, as in the tuning).
        """
        del seed
        option = normalize_feature_options([params["features"]])[0]
        c_index = int(params["c_index"])
        penalties = self.settings.inverse_penalties
        if not 0 <= c_index < len(penalties) or penalties[c_index] != float(
            params["C"]
        ):
            raise ValueError("The chosen C is not at c_index of the grid.")
        X = _proteome(train, "logit_interval fit")
        fold = prepare_interval_fold(train)
        columns = fold.positions(option)
        x = X.to_numpy(np.float64)[:, columns]
        path = self._path(fold, x, n_points=c_index + 1)
        solution = path[-1]
        _, clip = survival_from_probs(solution.boundary_probs(x))
        names = tuple(str(c) for c in X.columns)
        return LogitIntervalFit(
            option=option,
            columns=names,
            features=tuple(names[j] for j in columns),
            boundaries=fold.boundaries,
            solution=solution,
            c_index=c_index,
            preselection=fold.preselection,
            n_rows=fold.n_rows,
            n_positive=int(fold.y.sum()),
            train_clip_fraction=float(clip),
            path_not_converged=int(sum(not s.converged for s in path)),
            train_lp_sd=float(np.std(solution.linear_predictor(x))),
        )

    def predict_risk(self, model: LogitIntervalFit, test: FoldData) -> FloatArray:
        """r̂ = mean over the boundaries of 1 − Ŝ(t_k | x)."""
        surv, _ = model.survival(_proteome(test, "logit_interval predict"))
        return risk_from_survival(surv)

    def predict_survival(
        self, model: LogitIntervalFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x): the clipped curve at the boundaries, interpolated between."""
        X = _proteome(test, "logit_interval predict")
        surv = model.survival_at(X, times)
        boundary_surv, _ = model.survival(X)
        for j, k in enumerate(_boundary_matches(model.boundaries, times)):
            if k is not None:
                surv[:, j] = boundary_surv[:, k]
        return surv

    def artifacts(
        self, model: LogitIntervalFit, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """The fit summary, the coefficients and the fold's preselection."""
        del train
        return {
            "fit": model.summary(),
            "coef": model.coefficients(),
            "preselection": model.preselection.table(),
        }


# -----------------------------------------------------------------------------
# The gradient-boosting comparator.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class HgbIntervalSettings:
    """Search space and fixed settings of ``hgb_interval``.

    Attributes:
        feature_options: Feature options (a categorical of the search).
        n_trials: Optuna trials per outer fold.
        learning_rate: Bounds of the log-uniform learning rate.
        max_leaf_nodes: Choices of the number of leaves.
        l2_regularization: Bounds of the log-uniform L2 penalty.
        n_startup_trials: Random trials before TPE models the objective.
        max_iter: Boosting iterations (scikit-learn's default, written out).
        max_bins: Histogram bins (scikit-learn's default).
        min_samples_leaf: Rows per leaf (scikit-learn's default).
        random_state: ``random_state`` of the estimator (unused by the fit
            without early stopping or feature subsampling; fixed anyway).
    """

    feature_options: tuple[str, ...] = FEATURE_OPTIONS
    n_trials: int = HGB_N_TRIALS
    learning_rate: tuple[float, float] = HGB_LEARNING_RATE
    max_leaf_nodes: tuple[int, ...] = HGB_MAX_LEAF_NODES
    l2_regularization: tuple[float, float] = HGB_L2_REGULARIZATION
    n_startup_trials: int = 10
    max_iter: int = 100
    max_bins: int = 255
    min_samples_leaf: int = 20
    random_state: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "feature_options", normalize_feature_options(self.feature_options)
        )
        lr = tuple(float(v) for v in self.learning_rate)
        l2 = tuple(float(v) for v in self.l2_regularization)
        leaves = tuple(int(v) for v in self.max_leaf_nodes)
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "l2_regularization", l2)
        object.__setattr__(self, "max_leaf_nodes", leaves)
        for name, bounds in (("learning_rate", lr), ("l2_regularization", l2)):
            if len(bounds) != 2 or not 0.0 < bounds[0] < bounds[1]:
                raise ValueError(f"{name} must be two increasing positive bounds.")
        if not leaves or len(set(leaves)) != len(leaves) or min(leaves) < 2:
            raise ValueError("max_leaf_nodes must be distinct integers >= 2.")
        for name in ("n_trials", "max_iter", "max_bins", "min_samples_leaf"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if int(self.n_startup_trials) < 0:
            raise ValueError("n_startup_trials must be non-negative.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity in the store)."""
        return {
            "feature_options": list(self.feature_options),
            "n_trials": int(self.n_trials),
            "learning_rate": list(self.learning_rate),
            "max_leaf_nodes": list(self.max_leaf_nodes),
            "l2_regularization": list(self.l2_regularization),
            "n_startup_trials": int(self.n_startup_trials),
            "max_iter": int(self.max_iter),
            "max_bins": int(self.max_bins),
            "min_samples_leaf": int(self.min_samples_leaf),
            "random_state": int(self.random_state),
        }

    @classmethod
    def from_config(
        cls, block: Mapping[str, Any], feature_options: Sequence[Any], seed: int
    ) -> HgbIntervalSettings:
        """Settings from ``interval.hgb``, the feature options and the seed."""
        lr = [float(v) for v in block["learning_rate"]]
        l2 = [float(v) for v in block["l2_regularization"]]
        if len(lr) != 2 or len(l2) != 2:
            raise ValueError("learning_rate and l2_regularization need two bounds.")
        return cls(
            feature_options=normalize_feature_options(feature_options),
            n_trials=int(block["n_trials"]),
            learning_rate=(lr[0], lr[1]),
            max_leaf_nodes=tuple(int(v) for v in block["max_leaf_nodes"]),
            l2_regularization=(l2[0], l2[1]),
            n_startup_trials=int(block["n_startup_trials"]),
            max_iter=int(block["max_iter"]),
            max_bins=int(block["max_bins"]),
            min_samples_leaf=int(block["min_samples_leaf"]),
            random_state=int(seed),
        )

    def estimator(
        self, learning_rate: float, max_leaf_nodes: int, l2_regularization: float
    ) -> HistGradientBoostingClassifier:
        """The classifier of one configuration (t_k monotone increasing)."""
        return HistGradientBoostingClassifier(
            learning_rate=float(learning_rate),
            max_iter=int(self.max_iter),
            max_leaf_nodes=int(max_leaf_nodes),
            min_samples_leaf=int(self.min_samples_leaf),
            l2_regularization=float(l2_regularization),
            max_bins=int(self.max_bins),
            monotonic_cst={TIME_COLUMN: 1},
            early_stopping=False,
            random_state=int(self.random_state),
        )


@dataclass(frozen=True)
class HgbIntervalFit:
    """The gradient-boosting classifier of one fit.

    Attributes:
        option: Feature option.
        columns: Columns of the train matrix (the test fold must match).
        features: Columns used, in the matrix's order.
        boundaries: t_k in days of the train fold.
        model: The fitted ``HistGradientBoostingClassifier``.
        hyperparameters: Learning rate, leaves and L2 penalty.
        preselection: Univariate Cox of the train fold.
        n_rows: Rows of the train interval table.
        n_positive: Of which with label 1.
        train_clip_fraction: Share of train patients × boundaries clipped.
        warnings: Warnings raised by the fit.
    """

    option: str
    columns: tuple[str, ...]
    features: tuple[str, ...]
    boundaries: FloatArray
    model: HistGradientBoostingClassifier
    hyperparameters: dict[str, float]
    preselection: UnivariateCox
    n_rows: int
    n_positive: int
    train_clip_fraction: float
    warnings: WarningLog = field(default_factory=WarningLog)

    def _x(self, X: pd.DataFrame) -> pd.DataFrame:
        _check_columns(X, self.columns, "hgb_interval")
        return X.loc[:, list(self.features)]

    def probs_at(self, X: pd.DataFrame, times: Sequence[float]) -> FloatArray:
        """p̂(x, t) of the model at any times (unclipped)."""
        return np.asarray(
            predict_at(self.model, self._x(X), list(times)), dtype=np.float64
        )

    def survival(self, X: pd.DataFrame) -> tuple[FloatArray, float]:
        """Clipped Ŝ(t_k | x) at the boundaries, and the clip fraction."""
        return survival_from_probs(self.probs_at(X, self.boundaries.tolist()))

    def summary(self) -> pd.DataFrame:
        """One row with the fitted state of the fold (aggregates only)."""
        row: dict[str, Any] = {
            "features": self.option,
            "n_features": len(self.features),
            **{k: float(v) for k, v in self.hyperparameters.items()},
            "n_trees": int(self.model.n_iter_),
            "n_rows": self.n_rows,
            "n_positive": self.n_positive,
            "train_clip_fraction": self.train_clip_fraction,
            "preselection_not_converged": int((~self.preselection.converged).sum()),
            **{f"warn_{k}": v for k, v in self.warnings.counts.items()},
        }
        for k, t in enumerate(self.boundaries, start=1):
            row[f"t{k}_days"] = float(t)
        return pd.DataFrame([row])


def _trial_value(trial: optuna.trial.FrozenTrial) -> float:
    """Mean inner C of a completed trial; NaN for a failed one."""
    if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
        return float("nan")
    value = float(trial.value)
    return value if math.isfinite(value) else float("nan")


def _fit_hgb(
    settings: HgbIntervalSettings,
    fold: IntervalFold,
    table_x: pd.DataFrame,
    hyperparameters: Mapping[str, Any],
) -> tuple[HistGradientBoostingClassifier, WarningLog]:
    estimator = settings.estimator(
        float(hyperparameters["learning_rate"]),
        int(hyperparameters["max_leaf_nodes"]),
        float(hyperparameters["l2_regularization"]),
    )
    log = WarningLog()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        estimator.fit(table_x, fold.y)
    log.add(records)
    return estimator, log


def _hgb_table(
    X: pd.DataFrame, train: FoldData, fold: IntervalFold, option: str
) -> pd.DataFrame:
    """The pooled table (t_k first) of a feature option."""
    assert train.time is not None and train.event is not None
    assert train.censor_time is not None
    table = build_interval_table(
        X.iloc[:, fold.positions(option)],
        train.time,
        train.event,
        train.censor_time,
        fold.boundaries,
    )
    return table.X


class HgbIntervalArm:
    """Gradient boosting on the interval table (``hgb_interval``).

    In each outer fold, Optuna's TPE sampler (seeded from the runner's fold
    generator) runs ``n_trials`` trials; a trial draws a feature option, a
    learning rate, a number of leaves and an L2 penalty, fits one classifier
    per inner fold on that fold's pooled table (boundaries and preselection
    from its inner train), and scores the mean inner C-index of r̂. The best
    trial (ties: the earlier) is refitted on the outer train fold. A trial
    whose inner folds cannot be scored is marked failed and never chosen;
    with no completed trial, the first trial's configuration is used.

    Args:
        settings: Search space and fixed settings.
        name: Store name of the arm.
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        settings: HgbIntervalSettings | None = None,
        *,
        name: str = "hgb_interval",
    ) -> None:
        self.settings = HgbIntervalSettings() if settings is None else settings
        self.name: str = name
        self.config: dict[str, Any] = {
            "model": "hist_gradient_boosting_interval",
            "selection": "mean_inner_c",
            "search": "optuna_tpe",
            "intervals": N_INTERVALS,
            "time_constraint": "monotone_increasing",
            "preselection": "univariate_cox_wald_breslow",
            "survival_off_boundaries": "model_at_t",
            "sklearn_version": str(sklearn.__version__),
            "optuna_version": str(optuna.__version__),
            **self.settings.as_config(),
        }

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Search the configuration with Optuna on the inner folds.

        Args:
            train: The outer train fold (unused).
            inner_folds: Its inner splits, each preprocessed on inner train.
            rng: The runner's fold generator; seeds the TPE sampler.

        Returns:
            ``features``, ``learning_rate``, ``max_leaf_nodes`` and
            ``l2_regularization`` (the choice); ``best_trial`` and ``inner_c``
            (its mean inner C); ``trials`` (every trial: its configuration,
            mean and per-fold inner C, state); ``n_trials_failed``;
            ``sampler_seed``; ``warnings`` (counts over the inner fits);
            ``max_clip_fraction`` (inner validation).
        """
        del train
        settings = self.settings
        sampler_seed = int(rng.integers(0, 2**31 - 1))
        folds: list[IntervalFold | None] = []
        for inner in inner_folds:
            try:
                folds.append(prepare_interval_fold(inner.train))
            except ValueError:
                folds.append(None)
        tables: dict[tuple[int, str], pd.DataFrame] = {}
        log = WarningLog()
        max_clip = [0.0]

        def score(trial: optuna.trial.Trial) -> float:
            config = {
                "features": trial.suggest_categorical(
                    "features", list(settings.feature_options)
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate", *settings.learning_rate, log=True
                ),
                "max_leaf_nodes": trial.suggest_categorical(
                    "max_leaf_nodes", list(settings.max_leaf_nodes)
                ),
                "l2_regularization": trial.suggest_float(
                    "l2_regularization", *settings.l2_regularization, log=True
                ),
            }
            option = str(config["features"])
            fold_c: list[float] = []
            for j, (inner, fold) in enumerate(zip(inner_folds, folds, strict=True)):
                if fold is None:
                    fold_c.append(float("nan"))
                    continue
                X_train = _proteome(inner.train, "hgb_interval tune")
                X_val = _proteome(inner.val, "hgb_interval tune")
                try:
                    if (j, option) not in tables:
                        tables[(j, option)] = _hgb_table(
                            X_train, inner.train, fold, option
                        )
                    model, fit_log = _fit_hgb(
                        settings, fold, tables[(j, option)], config
                    )
                    log.merge(fit_log)
                    columns = fold.positions(option)
                    surv, clip = survival_from_probs(
                        predict_at(
                            model, X_val.iloc[:, columns], fold.boundaries.tolist()
                        )
                    )
                except ValueError:
                    fold_c.append(float("nan"))
                    continue
                max_clip[0] = max(max_clip[0], clip)
                fold_c.append(_c_index(inner.val, risk_from_survival(surv)))
            trial.set_user_attr("fold_c", [None if np.isnan(c) else c for c in fold_c])
            return score_alpha(0.0, fold_c).mean_cindex

        verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        try:
            sampler = optuna.samplers.TPESampler(
                seed=sampler_seed, n_startup_trials=int(settings.n_startup_trials)
            )
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(score, n_trials=int(settings.n_trials))
        finally:
            optuna.logging.set_verbosity(verbosity)

        trials = sorted(study.trials, key=lambda t: t.number)
        values = [_trial_value(t) for t in trials]
        finite = [v for v in values if not math.isnan(v)]
        # Ties go to the earlier trial; with no completed trial, the first.
        best_position = values.index(max(finite)) if finite else 0
        best = trials[best_position]
        record = [
            {
                "number": int(t.number),
                "state": t.state.name,
                **{k: t.params[k] for k in sorted(t.params)},
                "mean_c": None if math.isnan(v) else v,
                "fold_c": t.user_attrs.get("fold_c"),
            }
            for t, v in zip(trials, values, strict=True)
        ]
        best_value = values[best_position]
        return {
            "features": str(best.params["features"]),
            "learning_rate": float(best.params["learning_rate"]),
            "max_leaf_nodes": int(best.params["max_leaf_nodes"]),
            "l2_regularization": float(best.params["l2_regularization"]),
            "best_trial": int(best.number),
            "inner_c": None if math.isnan(best_value) else best_value,
            "trials": record,
            "n_trials_failed": len(trials) - len(finite),
            "sampler_seed": sampler_seed,
            "warnings": log.as_dict(),
            "max_clip_fraction": float(max_clip[0]),
        }

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> HgbIntervalFit:
        """Refit the chosen configuration on ``train`` (``seed`` unused)."""
        del seed
        option = normalize_feature_options([params["features"]])[0]
        hyperparameters = {
            "learning_rate": float(params["learning_rate"]),
            "max_leaf_nodes": float(int(params["max_leaf_nodes"])),
            "l2_regularization": float(params["l2_regularization"]),
        }
        X = _proteome(train, "hgb_interval fit")
        fold = prepare_interval_fold(train)
        table_x = _hgb_table(X, train, fold, option)
        model, log = _fit_hgb(self.settings, fold, table_x, hyperparameters)
        columns = fold.positions(option)
        names = tuple(str(c) for c in X.columns)
        fitted = HgbIntervalFit(
            option=option,
            columns=names,
            features=tuple(names[j] for j in columns),
            boundaries=fold.boundaries,
            model=model,
            hyperparameters=hyperparameters,
            preselection=fold.preselection,
            n_rows=fold.n_rows,
            n_positive=int(fold.y.sum()),
            train_clip_fraction=0.0,
            warnings=log,
        )
        _, clip = fitted.survival(X)
        return replace(fitted, train_clip_fraction=float(clip))

    def predict_risk(self, model: HgbIntervalFit, test: FoldData) -> FloatArray:
        """r̂ = mean over the boundaries of 1 − Ŝ(t_k | x)."""
        surv, _ = model.survival(_proteome(test, "hgb_interval predict"))
        return risk_from_survival(surv)

    def predict_survival(
        self, model: HgbIntervalFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """The clipped curve at the boundaries; 1 − p̂(x, t) elsewhere."""
        X = _proteome(test, "hgb_interval predict")
        surv = 1.0 - model.probs_at(X, times)
        boundary_surv, _ = model.survival(X)
        for j, k in enumerate(_boundary_matches(model.boundaries, times)):
            if k is not None:
                surv[:, j] = boundary_surv[:, k]
        return np.asarray(surv, dtype=np.float64)

    def artifacts(
        self, model: HgbIntervalFit, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """The fit summary and the fold's preselection."""
        del train
        return {"fit": model.summary(), "preselection": model.preselection.table()}
