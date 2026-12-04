"""Predictive survival baselines.

The value of the proteomic representations is defined *against* these
baselines: a C-index means nothing in isolation, only relative to the
clinical and linear-opaque floors established here.

The **pure clinical baseline** is a ridge-penalized Cox model over the nine
baseline clinical covariates, with no proteomics. Ridge
(not LASSO) is deliberate — at nine covariates there is no selection problem,
and we want a stable full-information reference (selection over the
7,005-protein matrix is the Cox elastic net, :class:`CoxnetArm`).

Anti-leakage is structural. ``ClinicalCoxBaseline`` learns its imputation
medians/modes, its standardization statistics, and the Cox coefficients on the
train fold only (inside a scikit-learn :class:`~sklearn.pipeline.Pipeline`);
:meth:`ClinicalCoxBaseline.predict_risk` consumes only that fitted state, so a
test fold can never influence its own transformation. The ridge strength is
selected on the **inner** folds of the nested-CV structure.

The per-fold orchestration in :func:`run_clinical_baseline_cv` is intentionally
specific to the single-repetition clinical script (``baseline.model=clinical``)
and is kept for it. The clinical models also run through the shared runner
(:func:`tfm.training.nested_cv.run_nested_cv`) as three arms built by
:func:`make_clinical_arm`: ``clinical_light``, ``clinical_full`` (the same
model) and ``clinical_csf`` (``clinical_full`` plus the logs of Aβ42, total tau
and pTau181; ADR-0018). They share the model, the α grid and the selection
rule, and differ only in their covariates (:data:`CLINICAL_ARMS`).

The first proteomic arm is ``coxnet`` (:class:`CoxnetArm`): a Cox elastic net
on the 7,005 proteins of the fold pipeline, the practical
comparator of TabPFN (Δ_práctico, ADR-0017 item 3).

``pca_cox`` (:class:`PcaCoxArm`) uses the first k principal components of
the train fold's proteome, standardized on train, in a Cox
ridge. Its Cox ridge on train-standardized inputs (:func:`fit_cox_ridge`,
:class:`CoxRidgeFit`) is written to be the head of the other representation
arms (``pc1_cox`` and the autoencoder arms).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
import sksurv
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.exceptions import NoComparablePairException
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis

from tfm.data.masks import sha256_file
from tfm.evaluation.bootstrap import bootstrap_cindex
from tfm.evaluation.metrics import (
    concordance,
    make_structured_target,
    time_dependent_auc,
)
from tfm.training.nested_cv import FoldData, InnerFold

FloatArray = npt.NDArray[np.float64]

# Canonical clinical covariate groups (baseline covariate table). Continuous columns
# get median imputation; categorical columns (sex as 0/1, APOE4 as the 0/1/2
# allele count) get mode imputation. Both groups are standardized because the
# ridge penalty is scale-sensitive.
CLINICAL_CONTINUOUS: tuple[str, ...] = (
    "age",
    "education",
    "mmse",
    "cdrsb",
    "adas13",
    "faq",
    "ravlt_immediate",
)
CLINICAL_CATEGORICAL: tuple[str, ...] = ("sex", "apoe4")
CLINICAL_COVARIATES: tuple[str, ...] = CLINICAL_CONTINUOUS + CLINICAL_CATEGORICAL
#: Continuous covariates of ``clinical_light`` (demographics only; with sex
#: and APOE4 it has four covariates).
CLINICAL_LIGHT_CONTINUOUS: tuple[str, ...] = ("age", "education")
#: CSF biomarkers of ``clinical_csf`` (Roche Elecsys; Aβ42 clipped at 1700 by
#: ADR-0018). They enter as natural logs; after the train-fold z-score the
#: base of the logarithm is irrelevant.
CSF_BIOMARKERS: tuple[str, ...] = ("abeta42", "ttau", "ptau181")

# Average Gregorian month, for the months -> days horizon conversion. Matches
# the survival literature convention and the 24-month ~ 730-day threshold used
# by the cohort filter (ADR-0007 / ADR-0009).
_MONTH_DAYS: float = 30.4375
# Cap of the log cumulative hazard in `breslow_survival`: exp(700) is finite in
# float64 and exp(-exp(700)) is exactly 0.
_LOG_HAZARD_CAP: float = 700.0
_SEX_MAP: dict[str, float] = {"M": 0.0, "F": 1.0}


class ClinicalCoxBaseline:
    """Ridge-penalized Cox model over the baseline clinical covariates.

    Encapsulates the full train-fold pipeline — encode → impute → standardize →
    Cox — so that the anti-leakage contract is structural: ``fit`` learns every
    statistic, ``predict_risk`` only reads the fitted state.

    Args:
        alpha: Ridge regularization strength passed to
            :class:`sksurv.linear_model.CoxPHSurvivalAnalysis`.
        continuous: Continuous covariate column names (median-imputed).
        categorical: Categorical covariate column names (mode-imputed). ``sex``
            is encoded ``M->0, F->1``; ``apoe4`` is the ordinal allele count.
        log: Continuous covariates that enter as their natural logarithm
            (the CSF biomarkers of ``clinical_csf``). The log is taken first,
            so the imputation median and the z-score are those of the logs; a
            value that is not positive raises. Default: none (the nine-covariate
            model).
    """

    def __init__(
        self,
        alpha: float,
        continuous: Sequence[str] = CLINICAL_CONTINUOUS,
        categorical: Sequence[str] = CLINICAL_CATEGORICAL,
        *,
        log: Sequence[str] = (),
    ) -> None:
        self.alpha = float(alpha)
        self.continuous: tuple[str, ...] = tuple(continuous)
        self.categorical: tuple[str, ...] = tuple(categorical)
        self.features: tuple[str, ...] = self.continuous + self.categorical
        self.log: tuple[str, ...] = tuple(log)
        not_continuous = [c for c in self.log if c not in self.continuous]
        if not_continuous:
            raise ValueError(
                f"log covariates must be continuous covariates: {not_continuous}."
            )
        if len(set(self.features)) != len(self.features):
            raise ValueError("A covariate is listed twice.")
        self._pipeline: Any | None = None

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a fully-numeric feature frame in canonical column order."""
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(
                f"ClinicalCoxBaseline is missing required covariates: {missing}."
            )
        encoded: dict[str, pd.Series] = {}
        for col in self.continuous:
            values = pd.to_numeric(X[col], errors="coerce").astype(float)
            if col in self.log:
                n_bad = int((values <= 0).sum())
                if n_bad:
                    raise ValueError(
                        f"{col}: {n_bad} values are not positive; the log is "
                        "undefined."
                    )
                values = np.log(values)
            encoded[col] = values
        for col in self.categorical:
            series = X[col]
            if col == "sex" and not pd.api.types.is_numeric_dtype(series):
                series = series.astype("string").map(_SEX_MAP)
            encoded[col] = pd.to_numeric(series, errors="coerce").astype(float)
        return pd.DataFrame(encoded, index=X.index)[list(self.features)]

    def _build_pipeline(self) -> Any:
        continuous_steps = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        categorical_steps = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                ),
                ("scale", StandardScaler()),
            ]
        )
        pre = ColumnTransformer(
            transformers=[
                ("continuous", continuous_steps, list(self.continuous)),
                ("categorical", categorical_steps, list(self.categorical)),
            ],
            remainder="drop",
        )
        return Pipeline(
            [("pre", pre), ("cox", CoxPHSurvivalAnalysis(alpha=self.alpha))]
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> ClinicalCoxBaseline:
        """Fit imputer, scaler, and Cox model on the train fold.

        Args:
            X: Train-fold covariate frame (one row per subject).
            y: Structured survival target aligned to ``X`` rows.

        Returns:
            ``self``, fitted.
        """
        encoded = self._encode(X)
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(encoded, y)
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Predict risk scores (higher = higher hazard) for ``X``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._pipeline is None:
            raise RuntimeError("ClinicalCoxBaseline.predict_risk called before fit.")
        encoded = self._encode(X)
        return np.asarray(self._pipeline.predict(encoded), dtype=float)

    def predict_survival(self, X: pd.DataFrame, times: Sequence[float]) -> FloatArray:
        """Ŝ(t | x) at each horizon, with Breslow's baseline of the train fold.

        Args:
            X: Covariate frame (one row per subject).
            times: Horizons in days, within the train follow-up.

        Returns:
            Array of shape ``(len(X), len(times))`` (:func:`breslow_survival`).

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._pipeline is None:
            raise RuntimeError(
                "ClinicalCoxBaseline.predict_survival called before fit."
            )
        hazard = self._pipeline.named_steps["cox"].cum_baseline_hazard_
        return breslow_survival(hazard.x, hazard.y, self.predict_risk(X), times)

    def coefficients(self) -> pd.DataFrame:
        """The fitted state, one row per covariate (aggregates of the train fold).

        Returns:
            Columns ``covariate``, ``coef`` (log hazard ratio per train
            standard deviation), ``impute_value`` (train median or mode, on
            the model's scale: the log for a logged covariate), ``mean`` and
            ``scale`` (of the z-score) and ``log``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._pipeline is None:
            raise RuntimeError("ClinicalCoxBaseline.coefficients called before fit.")
        pre = self._pipeline.named_steps["pre"]
        impute: list[float] = []
        mean: list[float] = []
        scale: list[float] = []
        for group, columns in (
            ("continuous", self.continuous),
            ("categorical", self.categorical),
        ):
            if not columns:
                continue
            steps = pre.named_transformers_[group].named_steps
            impute += [float(v) for v in steps["impute"].statistics_]
            mean += [float(v) for v in steps["scale"].mean_]
            scale += [float(v) for v in steps["scale"].scale_]
        coef = np.asarray(self._pipeline.named_steps["cox"].coef_, dtype=float)
        return pd.DataFrame(
            {
                "covariate": list(self.features),
                "coef": coef,
                "impute_value": impute,
                "mean": mean,
                "scale": scale,
                "log": [c in self.log for c in self.features],
            }
        )


def breslow_survival(
    hazard_times: npt.ArrayLike,
    cum_baseline_hazard: npt.ArrayLike,
    linear_predictor: npt.ArrayLike,
    times: Sequence[float] | npt.ArrayLike,
) -> FloatArray:
    """Survival of a Cox model at given horizons: S(t | x) = exp(−H₀(t) e^η).

    H₀ is Breslow's cumulative baseline hazard, a right-continuous step
    function that is 0 before the first train time. It equals
    ``CoxPHSurvivalAnalysis.predict_survival_function`` wherever that is
    defined; unlike it, a horizon before the first train time gives 1 instead
    of an error.

    Args:
        hazard_times: The train times at which H₀ is given, strictly
            increasing (``cum_baseline_hazard_.x``).
        cum_baseline_hazard: H₀ at those times (``cum_baseline_hazard_.y``).
        linear_predictor: η = xᵀβ, one per subject.
        times: Horizons, non-negative and not beyond the last train time.

    Returns:
        Array of shape ``(n_subjects, n_times)`` with values in ``[0, 1]``.

    Raises:
        ValueError: On inconsistent inputs, or a horizon beyond the last train
            time (the estimator is undefined there and is not extrapolated).
    """
    x = np.asarray(hazard_times, dtype=np.float64)
    y = np.asarray(cum_baseline_hazard, dtype=np.float64)
    eta = np.asarray(linear_predictor, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size == 0:
        raise ValueError("hazard_times and cum_baseline_hazard must be aligned 1-D.")
    if bool((np.diff(x) <= 0).any()) or bool((np.diff(y) < 0).any()):
        raise ValueError(
            "The baseline hazard must have increasing times and be non-decreasing."
        )
    if eta.ndim != 1 or t.ndim != 1:
        raise ValueError("linear_predictor and times must be 1-D.")
    if not np.isfinite(t).all() or bool((t < 0).any()):
        raise ValueError("Horizons must be finite and non-negative.")
    n_beyond = int((t > x[-1]).sum())
    if n_beyond:
        raise ValueError(
            f"{n_beyond} horizons are beyond the last train time ({x[-1]:g} days): "
            "Breslow's baseline is undefined there."
        )
    step = np.searchsorted(x, t, side="right") - 1
    h0 = np.where(step >= 0, y[np.clip(step, 0, None)], 0.0)
    # H(t | x) = exp(eta + log H0(t)), computed in logs and capped so that an
    # extreme linear predictor gives survival 0 (or 1 while H0 = 0) instead of
    # an overflow.
    positive = h0 > 0
    cum_hazard = np.zeros((eta.shape[0], t.shape[0]), dtype=np.float64)
    cum_hazard[:, positive] = np.exp(
        np.minimum(eta[:, None] + np.log(h0[positive])[None, :], _LOG_HAZARD_CAP)
    )
    return np.asarray(np.exp(-cum_hazard), dtype=np.float64)


class AlphaScore(NamedTuple):
    """Inner-CV score for one ridge strength."""

    alpha: float
    mean_cindex: float
    fold_cindices: tuple[float, ...]


class AlphaSelection(NamedTuple):
    """Result of inner-CV ridge-strength selection."""

    best_alpha: float
    scores: tuple[AlphaScore, ...]


class ClinicalBaselineResult(NamedTuple):
    """Outputs of the single-repetition clinical nested-CV run."""

    table: pd.DataFrame
    oof: pd.DataFrame
    alpha_selections: tuple[AlphaSelection, ...]


def _subset(
    X: pd.DataFrame, y: np.ndarray, rids: Sequence[int]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Slice ``X`` (RID-indexed) and the aligned target ``y`` to ``rids``."""
    pos = X.index.get_indexer(pd.Index(list(rids)))
    if bool((pos < 0).any()):
        missing = [r for r, p in zip(rids, pos, strict=True) if p < 0]
        raise KeyError(f"RIDs not present in feature frame: {missing[:10]}")
    return X.iloc[pos], y[pos]


def select_ridge_alpha(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    inner_folds: Sequence[Mapping[str, Any]],
    alphas: Sequence[float],
    *,
    continuous: Sequence[str] = CLINICAL_CONTINUOUS,
    categorical: Sequence[str] = CLINICAL_CATEGORICAL,
) -> AlphaSelection:
    """Pick the ridge strength maximizing mean inner-validation C-index.

    Args:
        X_train: Outer-train covariate frame, indexed by RID.
        y_train: Structured target aligned to ``X_train`` rows.
        inner_folds: Inner-fold dicts (``train_rids`` / ``val_rids``),
            whose RIDs are subsets of ``X_train``'s index.
        alphas: Candidate ridge strengths (evaluated in the given order).
        continuous: Continuous covariate names forwarded to the model.
        categorical: Categorical covariate names forwarded to the model.

    Returns:
        An :class:`AlphaSelection` with the best alpha and the per-alpha scores.
        Ties resolve to the first (smallest) alpha via :func:`numpy.argmax`. If
        no alpha scores on any inner fold (degenerate data), the first alpha is
        returned as a documented fallback.
    """
    scores: list[AlphaScore] = []
    for alpha in alphas:
        fold_cindices: list[float] = []
        for inner in inner_folds:
            X_itr, y_itr = _subset(X_train, y_train, inner["train_rids"])
            X_ival, y_ival = _subset(X_train, y_train, inner["val_rids"])
            try:
                model = ClinicalCoxBaseline(
                    alpha, continuous=continuous, categorical=categorical
                ).fit(X_itr, y_itr)
                fold_cindices.append(concordance(y_ival, model.predict_risk(X_ival)))
            except (NoComparablePairException, ValueError, ArithmeticError):
                fold_cindices.append(float("nan"))
        scores.append(score_alpha(alpha, fold_cindices))
    return AlphaSelection(best_alpha=best_alpha(scores), scores=tuple(scores))


def score_alpha(alpha: float, fold_cindices: Sequence[float]) -> AlphaScore:
    """Inner-CV score of one ridge strength: the mean of its estimable folds.

    Args:
        alpha: The ridge strength.
        fold_cindices: Its validation C-index on each inner fold; NaN where
            the fold could not be scored.

    Returns:
        The :class:`AlphaScore`; its mean is NaN if no fold could be scored.
    """
    finite = [c for c in fold_cindices if not np.isnan(c)]
    mean_c = float(np.mean(finite)) if finite else float("nan")
    return AlphaScore(
        alpha=float(alpha), mean_cindex=mean_c, fold_cindices=tuple(fold_cindices)
    )


def best_alpha(scores: Sequence[AlphaScore]) -> float:
    """The ridge strength with the highest mean inner C-index.

    The single selection rule of every Cox ridge model of the project: ties
    resolve to the first candidate of the grid, and if no candidate could be
    scored the first one is returned as a documented fallback.

    Args:
        scores: One :class:`AlphaScore` per candidate, in grid order.

    Returns:
        The chosen α.
    """
    if not scores:
        raise ValueError("No candidate to choose from.")
    means = np.array([s.mean_cindex for s in scores], dtype=float)
    if np.all(np.isnan(means)):
        return float(scores[0].alpha)
    return float(scores[int(np.nanargmax(means))].alpha)


def _prepare(
    covariates: pd.DataFrame, cohort: pd.DataFrame, features: Sequence[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Align covariates and cohort by RID; return (X, structured y)."""
    cov = covariates.set_index("RID") if "RID" in covariates.columns else covariates
    coh = cohort.set_index("RID") if "RID" in cohort.columns else cohort
    for col in ("event", "time_to_event_days"):
        if col not in coh.columns:
            raise ValueError(f"cohort is missing required column {col!r}.")
    missing = [c for c in features if c not in cov.columns]
    if missing:
        raise ValueError(f"covariates is missing required columns: {missing}.")

    coh = coh.loc[cov.index]
    if coh[["event", "time_to_event_days"]].isna().to_numpy().any():
        raise ValueError("cohort has NaN in event/time_to_event_days after alignment.")
    y = make_structured_target(
        coh["event"].to_numpy(), coh["time_to_event_days"].to_numpy()
    )
    return cov[list(features)].copy(), y


def run_clinical_baseline_cv(
    covariates: pd.DataFrame,
    cohort: pd.DataFrame,
    splits: Sequence[Mapping[str, Any]],
    *,
    alphas: Sequence[float],
    eval_times_months: Sequence[int] = (24, 36, 48),
    n_boot: int = 1000,
    boot_seed: int = 0,
    continuous: Sequence[str] = CLINICAL_CONTINUOUS,
    categorical: Sequence[str] = CLINICAL_CATEGORICAL,
) -> ClinicalBaselineResult:
    """Run the single-repetition nested-CV clinical baseline.

    For each outer fold, the ridge strength is tuned on the inner folds, the
    model is refit on the full outer-train fold, and risk scores are produced
    for the held-out outer-test fold. Out-of-fold (OOF) predictions are pooled
    across folds for the aggregate row, whose C-index carries a bootstrap CI.

    Args:
        covariates: Baseline covariate table (``RID`` column or index).
        cohort: Cohort with ``event`` and ``time_to_event_days``.
        splits: Nested-CV structure (one dict per outer fold).
        alphas: Candidate ridge strengths for inner-CV selection.
        eval_times_months: Horizons for time-dependent AUC (converted to days).
        n_boot: Bootstrap replicates for the aggregate C-index CI.
        boot_seed: Seed for the bootstrap RNG.
        continuous: Continuous covariate names.
        categorical: Categorical covariate names.

    Returns:
        A :class:`ClinicalBaselineResult` with the per-fold + aggregate metrics
        table, the pooled OOF predictions, and the per-fold alpha selections.
    """
    features = tuple(continuous) + tuple(categorical)
    X, y = _prepare(covariates, cohort, features)
    eval_times_days = [float(m) * _MONTH_DAYS for m in eval_times_months]
    auc_cols = [f"td_auc_{m}m" for m in eval_times_months]

    rows: list[dict[str, Any]] = []
    alpha_selections: list[AlphaSelection] = []
    oof_rid: list[int] = []
    oof_event: list[bool] = []
    oof_time: list[float] = []
    oof_risk: list[float] = []

    for fold in splits:
        outer_train = list(fold["train_rids"]) + list(fold["val_rids"])
        outer_test = list(fold["test_rids"])
        X_tr, y_tr = _subset(X, y, outer_train)
        X_te, y_te = _subset(X, y, outer_test)

        selection = select_ridge_alpha(
            X_tr,
            y_tr,
            fold["inner_folds"],
            alphas,
            continuous=continuous,
            categorical=categorical,
        )
        alpha_selections.append(selection)

        model = ClinicalCoxBaseline(
            selection.best_alpha, continuous=continuous, categorical=categorical
        ).fit(X_tr, y_tr)
        risk_te = model.predict_risk(X_te)

        c_index = concordance(y_te, risk_te)
        td = time_dependent_auc(y_tr, y_te, risk_te, eval_times_days)

        row: dict[str, Any] = {
            "fold": int(fold["outer_fold"]),
            "n_train": int(len(outer_train)),
            "n_test": int(len(outer_test)),
            "n_events_test": int(np.asarray(y_te["event"]).sum()),
            "best_alpha": float(selection.best_alpha),
            "c_index": float(c_index),
            "c_index_ci_low": float("nan"),
            "c_index_ci_high": float("nan"),
        }
        for col, value in zip(auc_cols, td, strict=True):
            row[col] = float(value)
        rows.append(row)

        oof_rid.extend(int(r) for r in outer_test)
        oof_event.extend(bool(e) for e in np.asarray(y_te["event"]))
        oof_time.extend(float(t) for t in np.asarray(y_te["time"]))
        oof_risk.extend(float(r) for r in risk_te)

    # Aggregate: pooled out-of-fold predictions (each subject scored once).
    y_oof = make_structured_target(oof_event, oof_time)
    risk_oof = np.asarray(oof_risk, dtype=float)
    ci = bootstrap_cindex(y_oof, risk_oof, n_boot=n_boot, seed=boot_seed)
    td_oof = time_dependent_auc(y_oof, y_oof, risk_oof, eval_times_days)

    agg_row: dict[str, Any] = {
        "fold": "aggregate",
        "n_train": int(len(X)),
        "n_test": int(len(oof_rid)),
        "n_events_test": int(np.asarray(y_oof["event"]).sum()),
        "best_alpha": float("nan"),
        "c_index": float(ci.point),
        "c_index_ci_low": float(ci.low),
        "c_index_ci_high": float(ci.high),
    }
    for col, value in zip(auc_cols, td_oof, strict=True):
        agg_row[col] = float(value)
    rows.append(agg_row)

    column_order = [
        "fold",
        "n_train",
        "n_test",
        "n_events_test",
        "best_alpha",
        "c_index",
        "c_index_ci_low",
        "c_index_ci_high",
        *auc_cols,
    ]
    table = pd.DataFrame(rows)[column_order]
    oof = pd.DataFrame(
        {
            "RID": oof_rid,
            "event": oof_event,
            "time_to_event_days": oof_time,
            "risk": oof_risk,
        }
    )
    return ClinicalBaselineResult(
        table=table, oof=oof, alpha_selections=tuple(alpha_selections)
    )


# -----------------------------------------------------------------------------
# The clinical models as arms of the shared runner.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ClinicalArmSpec:
    """Covariates of one clinical arm.

    Attributes:
        name: Arm name (the store name).
        continuous: Continuous covariates (train-median imputation).
        categorical: Categorical covariates (train-mode imputation).
        log: Continuous covariates that enter as natural logs.
    """

    name: str
    continuous: tuple[str, ...]
    categorical: tuple[str, ...]
    log: tuple[str, ...] = ()

    @property
    def features(self) -> tuple[str, ...]:
        """Every covariate, in model order."""
        return self.continuous + self.categorical


#: The three clinical arms (preregistered).
#: ``clinical_full`` is exactly the nine-covariate :class:`ClinicalCoxBaseline`.
#: None of them reads ``abeta42_saturated_high`` (exploratory indicator
#: sensitivity only, ADR-0018 item 4).
CLINICAL_ARMS: dict[str, ClinicalArmSpec] = {
    "clinical_light": ClinicalArmSpec(
        "clinical_light", CLINICAL_LIGHT_CONTINUOUS, CLINICAL_CATEGORICAL
    ),
    "clinical_full": ClinicalArmSpec(
        "clinical_full", CLINICAL_CONTINUOUS, CLINICAL_CATEGORICAL
    ),
    "clinical_csf": ClinicalArmSpec(
        "clinical_csf",
        CLINICAL_CONTINUOUS + CSF_BIOMARKERS,
        CLINICAL_CATEGORICAL,
        log=CSF_BIOMARKERS,
    ),
}


class ClinicalCoxArm:
    """A clinical Cox ridge model as an arm of ``run_nested_cv``.

    The ridge strength is chosen in each outer fold by the mean validation
    C-index of its inner folds (:func:`best_alpha`), the model is refitted on
    the outer train fold, and imputation, z-score and Breslow baseline come
    from that train fold only (:class:`ClinicalCoxBaseline`). Deterministic:
    it takes no seeds and no masks.

    Args:
        spec: The covariates of the arm.
        alphas: Candidate ridge strengths, in the order they are tried.
    """

    uses_proteomics: bool = False

    def __init__(self, spec: ClinicalArmSpec, alphas: Sequence[float]) -> None:
        self.spec = spec
        self.name: str = spec.name
        self.alphas: tuple[float, ...] = tuple(float(a) for a in alphas)
        if not self.alphas:
            raise ValueError("The alpha grid is empty.")
        if any(not np.isfinite(a) or a <= 0 for a in self.alphas):
            raise ValueError("Ridge strengths must be positive and finite.")
        if len(set(self.alphas)) != len(self.alphas):
            raise ValueError("The alpha grid repeats a value.")
        # Fails here, not inside a worker, if the covariates are inconsistent.
        self.model(self.alphas[0])
        #: Identifies the arm in the store: a store is never merged across
        #: different grids or covariate sets.
        self.config: dict[str, Any] = {
            "model": "cox_ridge",
            "selection": "mean_inner_c",
            "alphas": list(self.alphas),
            "continuous": list(spec.continuous),
            "categorical": list(spec.categorical),
            "log": list(spec.log),
        }

    def model(self, alpha: float) -> ClinicalCoxBaseline:
        """An unfitted model of this arm with ridge strength ``alpha``."""
        return ClinicalCoxBaseline(
            alpha,
            continuous=self.spec.continuous,
            categorical=self.spec.categorical,
            log=self.spec.log,
        )

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Choose α by the mean inner validation C-index.

        Args:
            train: The outer train fold (only checked: a missing covariate or
                a non-positive value under a log raises here instead of being
                counted as a fold that could not be scored).
            inner_folds: Its inner splits.
            rng: Unused (the search is a deterministic grid).

        Returns:
            ``alpha`` (the choice), ``inner_c`` (mean inner C of every α of
            the grid, ``None`` where no fold could be scored) and
            ``n_inner_failed`` (fits or scores that failed, over the grid).
        """
        del rng
        self.model(self.alphas[0])._encode(train.clinical)
        scores: list[AlphaScore] = []
        for alpha in self.alphas:
            fold_cindices: list[float] = []
            for fold in inner_folds:
                # The same failures as `select_ridge_alpha`: a
                # fold that cannot be fitted or scored counts as missing, and
                # their number is reported so that it is never silent.
                try:
                    fitted = self.model(alpha).fit(fold.train.clinical, fold.train.y)
                    fold_cindices.append(
                        concordance(fold.val.y, fitted.predict_risk(fold.val.clinical))
                    )
                except (NoComparablePairException, ValueError, ArithmeticError):
                    fold_cindices.append(float("nan"))
            scores.append(score_alpha(alpha, fold_cindices))
        return {
            "alpha": best_alpha(scores),
            "inner_c": [
                None if np.isnan(s.mean_cindex) else s.mean_cindex for s in scores
            ],
            "n_inner_failed": int(
                sum(int(np.isnan(c)) for s in scores for c in s.fold_cindices)
            ),
        }

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> ClinicalCoxBaseline:
        """Fit on ``train`` with the chosen α (``seed`` is unused)."""
        del seed
        return self.model(float(params["alpha"])).fit(train.clinical, train.y)

    def predict_risk(self, model: ClinicalCoxBaseline, test: FoldData) -> FloatArray:
        """Linear predictor of the Cox model (higher = higher hazard)."""
        return model.predict_risk(test.clinical)

    def predict_survival(
        self, model: ClinicalCoxBaseline, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x) with Breslow's baseline of the train fold."""
        return model.predict_survival(test.clinical, times)

    def artifacts(
        self, model: ClinicalCoxBaseline, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """The fitted coefficients and train statistics of the fold."""
        del train
        return {"coef": model.coefficients()}


def make_clinical_arm(name: str, alphas: Sequence[float]) -> ClinicalCoxArm:
    """One of the clinical arms of :data:`CLINICAL_ARMS`.

    Args:
        name: A key of :data:`CLINICAL_ARMS`.
        alphas: Candidate ridge strengths (``baseline.ridge_alphas``).

    Returns:
        The arm, ready for :func:`tfm.training.nested_cv.run_nested_cv`.

    Raises:
        ValueError: Unknown arm name.
    """
    if name not in CLINICAL_ARMS:
        raise ValueError(
            f"Unknown clinical arm {name!r}; expected one of {sorted(CLINICAL_ARMS)}."
        )
    return ClinicalCoxArm(CLINICAL_ARMS[name], alphas)


# -----------------------------------------------------------------------------
# Cox elastic net on the proteome (arm `coxnet`).
# -----------------------------------------------------------------------------

#: L1 shares of the grid (preregistered).
COXNET_L1_RATIOS: tuple[float, ...] = (0.1, 0.5, 0.9, 1.0)
#: Length of the α path of each L1 share.
COXNET_N_ALPHAS: int = 50
#: Warning categories counted by the arm (``warnings`` of the params and of
#: the ``fit`` artifact). ``convergence``: scikit-survival's
#: ``ConvergenceWarning`` (the coordinate descent reached ``max_iter``);
#: ``all_zero``: its "all coefficients are zero" warning (the whole fitted
#: path is the null model); ``other``: anything else.
WARNING_KINDS: tuple[str, ...] = ("convergence", "all_zero", "other")
_ALL_ZERO_MESSAGE = "all coefficients are zero"
#: Longest warning text kept in the params (the rest is cut).
_MESSAGE_CHARS = 200


@dataclass(frozen=True)
class CoxnetSettings:
    """Search space and solver settings of the ``coxnet`` arm.

    Attributes:
        l1_ratios: L1 shares ρ of the elastic net, in grid order (ties of
            the mean inner C go to the first).
        n_alphas: Length of the α path computed on each outer train fold.
        alpha_min_ratio: α_min / α_max of the path; ``"auto"`` is
            scikit-survival's rule (0.01 when there are fewer patients than
            proteins, as here).
        max_iter: Coordinate-descent iterations before scikit-survival
            warns that it stopped early.
        tol: Convergence tolerance of the coordinate descent.
    """

    l1_ratios: tuple[float, ...] = COXNET_L1_RATIOS
    n_alphas: int = COXNET_N_ALPHAS
    alpha_min_ratio: float | str = "auto"
    max_iter: int = 100_000
    tol: float = 1e-7

    def __post_init__(self) -> None:
        ratios = tuple(float(r) for r in self.l1_ratios)
        object.__setattr__(self, "l1_ratios", ratios)
        if not ratios:
            raise ValueError("The L1 grid is empty.")
        if any(not (0.0 < r <= 1.0) for r in ratios):
            raise ValueError("L1 ratios must lie in (0, 1].")
        if len(set(ratios)) != len(ratios):
            raise ValueError("The L1 grid repeats a value.")
        if int(self.n_alphas) < 1:
            raise ValueError("n_alphas must be at least 1.")
        ratio = self.alpha_min_ratio
        valid = ratio == "auto" if isinstance(ratio, str) else 0.0 < float(ratio) < 1.0
        if not valid:
            raise ValueError("alpha_min_ratio must be 'auto' or a number in (0, 1).")
        if int(self.max_iter) < 1 or not (float(self.tol) > 0.0):
            raise ValueError("max_iter and tol must be positive.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity in the store)."""
        return {
            "l1_ratios": list(self.l1_ratios),
            "n_alphas": int(self.n_alphas),
            "alpha_min_ratio": (
                self.alpha_min_ratio
                if isinstance(self.alpha_min_ratio, str)
                else float(self.alpha_min_ratio)
            ),
            "max_iter": int(self.max_iter),
            "tol": float(self.tol),
        }

    @classmethod
    def from_config(cls, block: Mapping[str, Any]) -> CoxnetSettings:
        """Settings from a config block (``baseline.coxnet``)."""
        ratio = block.get("alpha_min_ratio", "auto")
        return cls(
            l1_ratios=tuple(float(r) for r in block["l1_ratios"]),
            n_alphas=int(block["n_alphas"]),
            alpha_min_ratio=ratio if isinstance(ratio, str) else float(ratio),
            max_iter=int(block.get("max_iter", 100_000)),
            tol=float(block.get("tol", 1e-7)),
        )


def ratio_key(l1_ratio: float) -> str:
    """Key of an L1 share in the JSON params (``"0.1"``, ``"1.0"``)."""
    return repr(float(l1_ratio))


def _empty_warning_counts() -> dict[str, int]:
    return {kind: 0 for kind in WARNING_KINDS}


@dataclass
class WarningLog:
    """Warnings raised while fitting, counted by kind (never filtered out).

    Attributes:
        counts: Number of warnings of each kind of :data:`WARNING_KINDS`.
        other_messages: Distinct texts of the ``other`` warnings (cut).
    """

    counts: dict[str, int] = field(default_factory=_empty_warning_counts)
    other_messages: list[str] = field(default_factory=list)

    def add(self, records: Sequence[warnings.WarningMessage]) -> None:
        """Count recorded warnings by kind."""
        for record in records:
            message = str(record.message)
            if issubclass(record.category, ConvergenceWarning):
                self.counts["convergence"] += 1
            elif _ALL_ZERO_MESSAGE in message:
                self.counts["all_zero"] += 1
            else:
                self.counts["other"] += 1
                text = f"{record.category.__name__}: {message}"[:_MESSAGE_CHARS]
                if text not in self.other_messages:
                    self.other_messages.append(text)

    def merge(self, other: WarningLog) -> None:
        """Add the counts and messages of another log."""
        for kind in WARNING_KINDS:
            self.counts[kind] += other.counts[kind]
        for text in other.other_messages:
            if text not in self.other_messages:
                self.other_messages.append(text)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return {**self.counts, "other_messages": sorted(self.other_messages)}


@dataclass(frozen=True)
class CoxnetPath:
    """One fitted elastic-net path (a thin view of scikit-survival's model).

    Attributes:
        alphas: The α of the path, from the largest.
        coef: Coefficients, shape ``(n_features, len(alphas))``, one column
            per α.
        offset: ``x̄ᵀβ`` of the train fold per α: the linear predictor of a
            patient is ``xᵀβ − offset``, centred on the train fold.
        deviance_ratio: Share of the null deviance explained, per α.
        warnings: Warnings raised by the fit.
    """

    alphas: FloatArray
    coef: FloatArray
    offset: FloatArray
    deviance_ratio: FloatArray
    warnings: WarningLog

    def linear_predictor(self, X: npt.ArrayLike) -> FloatArray:
        """``X β − offset`` for every α: shape ``(n, len(alphas))``."""
        x = np.asarray(X, dtype=np.float64)
        return np.asarray(x @ self.coef - self.offset[None, :], dtype=np.float64)


def fit_coxnet_path(
    X: npt.ArrayLike,
    y: np.ndarray,
    l1_ratio: float,
    settings: CoxnetSettings,
    *,
    alphas: npt.ArrayLike | None = None,
) -> CoxnetPath:
    """Fit a Cox elastic-net path with scikit-survival, recording its warnings.

    Every warning raised by the fit is recorded and counted
    (:class:`WarningLog`) instead of being printed: the arm reports them per
    fold and the script logs them, so none is silenced. The Breslow baseline
    is not requested from scikit-survival (``fit_baseline_model=False``); the
    arm computes it for the chosen α with :func:`breslow_baseline`.

    Args:
        X: Train proteome (patients × proteins), z-scored on the train fold.
        y: Structured survival target of the same patients.
        l1_ratio: L1 share ρ.
        settings: Path length and solver settings.
        alphas: Explicit path (an outer path reused in an inner fold, or its
            prefix down to the chosen α); ``None`` computes a path of
            ``settings.n_alphas`` values on these data.

    Returns:
        The fitted :class:`CoxnetPath`.
    """
    model = CoxnetSurvivalAnalysis(
        l1_ratio=float(l1_ratio),
        n_alphas=int(settings.n_alphas),
        alphas=None if alphas is None else np.asarray(alphas, dtype=np.float64),
        alpha_min_ratio=settings.alpha_min_ratio,
        max_iter=int(settings.max_iter),
        tol=float(settings.tol),
        fit_baseline_model=False,
    )
    log = WarningLog()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        model.fit(np.asarray(X, dtype=np.float64), y)
    log.add(records)
    return CoxnetPath(
        alphas=np.asarray(model.alphas_, dtype=np.float64),
        coef=np.asarray(model.coef_, dtype=np.float64),
        offset=np.asarray(model.offset_, dtype=np.float64).reshape(-1),
        deviance_ratio=np.asarray(model.deviance_ratio_, dtype=np.float64),
        warnings=log,
    )


def breslow_baseline(
    linear_predictor: npt.ArrayLike, event: npt.ArrayLike, time: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Breslow's cumulative baseline hazard H₀ of a Cox model, computed stably.

    H₀(t) = Σ_{t_k ≤ t} d_k / Σ_{j: T_j ≥ t_k} exp(η_j), over the distinct
    times t_k with d_k events (Breslow's handling of ties). It is the
    estimator of scikit-survival's ``BreslowEstimator`` (same times, same
    values), but the risk-set sums are reverse cumulative sums of
    exp(η − max η) instead of a running total from which each time's leavers
    are subtracted. With a wide linear predictor (an elastic net near its
    smallest α reaches |η| ≈ 40 on these data) that subtraction loses all
    precision: the risk-set sum of the last times becomes 0 or negative and
    scikit-survival warns "overflow encountered in exp". Here no sum is ever
    subtracted, so H₀ stays finite and non-decreasing.

    Args:
        linear_predictor: η of the train patients (the model's risk score).
        event: Their event indicators.
        time: Their event or censoring times.

    Returns:
        ``(times, cum_hazard)``: the distinct train times, increasing, and
        H₀ at each (for :func:`breslow_survival`).

    Raises:
        ValueError: On inconsistent or non-finite inputs, or no event.
    """
    eta = np.asarray(linear_predictor, dtype=np.float64)
    events = np.asarray(event).astype(bool)
    times = np.asarray(time, dtype=np.float64)
    if eta.ndim != 1 or eta.shape != events.shape or eta.shape != times.shape:
        raise ValueError("linear_predictor, event and time must be aligned 1-D.")
    if eta.size == 0 or not (np.isfinite(eta).all() and np.isfinite(times).all()):
        raise ValueError("Inputs must be non-empty and finite.")
    if not events.any():
        raise ValueError("Breslow's estimator needs at least one event.")
    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    shift = float(eta.max())
    weight = np.exp(eta[order] - shift)
    unique_times, first = np.unique(t_sorted, return_index=True)
    # Risk set of t_k = every patient with T_j >= t_k = sorted rows first[k]:.
    at_risk = np.cumsum(weight[::-1])[::-1][first]
    n_events = np.add.reduceat(events[order].astype(np.float64), first)
    # Risk-set sums are those of exp(eta - shift): scale back once at the end.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        cum_hazard = np.cumsum(n_events / at_risk) * np.exp(-shift)
    if not np.isfinite(cum_hazard).all():
        raise ValueError(
            "Breslow's baseline is not finite: the linear predictor is too wide."
        )
    return unique_times.astype(np.float64), cum_hazard.astype(np.float64)


@dataclass(frozen=True)
class CoxnetFit:
    """The elastic net of one fold at its chosen (ρ, α).

    Attributes:
        features: Protein columns, in the order of ``coef``.
        coef: Coefficients (log hazard ratio per train standard deviation).
        offset: ``x̄ᵀβ`` of the train fold (centres the linear predictor).
        l1_ratio: The chosen ρ.
        alpha: The chosen α.
        alpha_index: Position of α in the outer path (0 = largest).
        hazard_times: Distinct train times of Breslow's baseline.
        cum_baseline_hazard: H₀ at those times (:func:`breslow_baseline`).
        deviance_ratio: Share of the null deviance explained on the train fold.
        train_lp_sd: Standard deviation of the train linear predictor.
        train_lp_max_abs: Largest |linear predictor| on the train fold.
        warnings: Warnings of the fit.
    """

    features: tuple[str, ...]
    coef: FloatArray
    offset: float
    l1_ratio: float
    alpha: float
    alpha_index: int
    hazard_times: FloatArray
    cum_baseline_hazard: FloatArray
    deviance_ratio: float
    train_lp_sd: float
    train_lp_max_abs: float
    warnings: WarningLog

    @property
    def n_nonzero(self) -> int:
        """Number of proteins with a non-zero coefficient."""
        return int(np.count_nonzero(self.coef))

    def linear_predictor(self, X: pd.DataFrame) -> FloatArray:
        """η = xᵀβ − offset (higher = higher hazard).

        Raises:
            ValueError: If the columns differ from the train fold's.
        """
        if tuple(str(c) for c in X.columns) != self.features:
            raise ValueError(
                "The proteome columns differ from those of the train fold "
                f"({X.shape[1]} columns against {len(self.features)})."
            )
        x = X.to_numpy(dtype=np.float64)
        return np.asarray(x @ self.coef - self.offset, dtype=np.float64)

    def coefficients(self) -> pd.DataFrame:
        """The non-zero coefficients: ``protein`` (SeqId) and ``coef``."""
        nonzero = np.flatnonzero(self.coef)
        return pd.DataFrame(
            {
                "protein": [self.features[k] for k in nonzero],
                "coef": self.coef[nonzero],
            }
        )

    def summary(self) -> pd.DataFrame:
        """One row with the fitted state of the fold (aggregates only)."""
        return pd.DataFrame(
            [
                {
                    "l1_ratio": self.l1_ratio,
                    "alpha": self.alpha,
                    "alpha_index": self.alpha_index,
                    "n_nonzero": self.n_nonzero,
                    "deviance_ratio": self.deviance_ratio,
                    "train_lp_sd": self.train_lp_sd,
                    "train_lp_max_abs": self.train_lp_max_abs,
                    **{f"warn_{k}": self.warnings.counts[k] for k in WARNING_KINDS},
                }
            ]
        )


class GridChoice(NamedTuple):
    """Chosen point of the (ρ, α) grid."""

    l1_ratio: float
    alpha_index: int


def best_grid_point(
    l1_ratios: Sequence[float], mean_c: Mapping[float, Sequence[float]]
) -> GridChoice:
    """The (ρ, α) with the highest mean inner C-index.

    The rule of :func:`best_alpha` on a two-dimensional grid read in order:
    ρ in the order of ``l1_ratios``, then α from the largest. Ties go to the
    first point in that order (the smaller ρ, then the larger α, i.e. the
    more penalized model), and if no point could be scored the first one (the
    null model of the first ρ) is the documented fallback.

    The rule only reads the order, so other grids use it too: ``pca_cox``
    passes the numbers of components k as the first coordinate and its ridge
    grid (from the smallest α) as the second, and ``GridChoice.l1_ratio`` is
    then the chosen k (ties: the smaller k, then the smaller α).

    Args:
        l1_ratios: The ρ of the grid (or another first coordinate), in order.
        mean_c: ρ → mean inner C of every α of its path (NaN = not scored).

    Returns:
        The chosen ρ and the index of α in its path.
    """
    flat: list[tuple[float, int, float]] = []
    for ratio in l1_ratios:
        for k, value in enumerate(mean_c[ratio]):
            flat.append((float(ratio), k, float(value)))
    if not flat:
        raise ValueError("No candidate to choose from.")
    values = np.array([v for _, _, v in flat], dtype=np.float64)
    if np.all(np.isnan(values)):
        return GridChoice(flat[0][0], flat[0][1])
    best = int(np.nanargmax(values))
    return GridChoice(flat[best][0], flat[best][1])


def _fold_matrix(fold: FoldData, where: str) -> pd.DataFrame:
    if fold.X is None:
        raise ValueError(f"{where}: the fold carries no proteome.")
    return fold.X


class CoxnetArm:
    """Cox elastic net on the 7,005 proteins (arm ``coxnet``).

    In each outer fold:

    1. for every ρ of the grid, a path of ``n_alphas`` α (from the α that
       zeroes every coefficient down to ``alpha_min_ratio`` times it) is
       computed on the **outer train** fold;
    2. each inner fold fits that same path on its inner train (the proteome
       preprocessed on inner train by the fold pipeline) and scores the
       validation C-index at every α;
    3. (ρ, α) is chosen by the mean inner C (:func:`best_grid_point`);
    4. the model is refitted on the outer train fold along the path of ρ down
       to the chosen α (warm starts, as in the tuning: the coefficients at
       that α are those of the full path) and gives the linear predictor of
       the test fold, plus Breslow's survival from the train fold
       (:func:`breslow_baseline`).

    The proteome is the fold pipeline's (ComBat → train-median imputation →
    train z-score), which the runner hands over in ``FoldData.X``; the arm
    reads nothing else (no clinical covariate). Deterministic: no seeds and
    no masks.

    Args:
        settings: Grid and solver settings.
        name: Store name of the arm.
    """

    uses_proteomics: bool = True

    def __init__(
        self, settings: CoxnetSettings | None = None, *, name: str = "coxnet"
    ) -> None:
        self.settings = CoxnetSettings() if settings is None else settings
        self.name: str = name
        #: Identifies the arm in the store: a store is never merged across
        #: other grids, solver settings or scikit-survival versions.
        self.config: dict[str, Any] = {
            "model": "cox_elastic_net",
            "selection": "mean_inner_c",
            "path": "outer_train",
            "breslow": "stable_reverse_cumsum",
            "sksurv_version": str(sksurv.__version__),
            **self.settings.as_config(),
        }

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Choose (ρ, α) by the mean inner validation C-index.

        Args:
            train: The outer train fold (its α paths are computed here).
            inner_folds: Its inner splits, each preprocessed on inner train.
            rng: Unused (the search is a deterministic grid).

        Returns:
            ``l1_ratio``, ``alpha`` and ``alpha_index`` (the choice);
            ``alphas`` and ``inner_c`` (ρ key → the path and the mean inner C
            of each α, ``None`` where no inner fold could be scored);
            ``n_inner_scored`` (inner folds scored at the chosen point);
            ``n_inner_failed`` (NaN cells of the ρ × α × inner-fold grid);
            ``warnings`` (counts of the path fits and of the inner fits).
        """
        del rng
        X_outer = _fold_matrix(train, "coxnet tune").to_numpy(dtype=np.float64)
        y_outer = train.y
        path_log = WarningLog()
        inner_log = WarningLog()
        alphas: dict[float, FloatArray] = {}
        for ratio in self.settings.l1_ratios:
            path = fit_coxnet_path(X_outer, y_outer, ratio, self.settings)
            path_log.merge(path.warnings)
            alphas[ratio] = path.alphas

        # fold_c[ratio][j, k]: validation C of inner fold j at alpha k.
        fold_c = {
            ratio: np.full((len(inner_folds), len(alphas[ratio])), np.nan)
            for ratio in self.settings.l1_ratios
        }
        for j, fold in enumerate(inner_folds):
            X_tr = _fold_matrix(fold.train, "coxnet tune").to_numpy(np.float64)
            X_val = _fold_matrix(fold.val, "coxnet tune").to_numpy(np.float64)
            y_val = fold.val.y
            for ratio in self.settings.l1_ratios:
                try:
                    path = fit_coxnet_path(
                        X_tr, fold.train.y, ratio, self.settings, alphas=alphas[ratio]
                    )
                except (ValueError, ArithmeticError, AssertionError):
                    # AssertionError: scikit-survival asserts finite
                    # coefficients after the fit. The fold stays NaN and is
                    # counted in `n_inner_failed`.
                    continue
                inner_log.merge(path.warnings)
                risk = path.linear_predictor(X_val)
                for k in range(risk.shape[1]):
                    try:
                        fold_c[ratio][j, k] = concordance(y_val, risk[:, k])
                    except NoComparablePairException:
                        fold_c[ratio][j, k] = np.nan

        mean_c: dict[float, list[float]] = {}
        for ratio, grid in fold_c.items():
            means: list[float] = []
            for k in range(grid.shape[1]):
                scores = score_alpha(float(alphas[ratio][k]), grid[:, k].tolist())
                means.append(scores.mean_cindex)
            mean_c[ratio] = means
        choice = best_grid_point(self.settings.l1_ratios, mean_c)
        chosen = fold_c[choice.l1_ratio][:, choice.alpha_index]
        return {
            "l1_ratio": choice.l1_ratio,
            "alpha": float(alphas[choice.l1_ratio][choice.alpha_index]),
            "alpha_index": int(choice.alpha_index),
            "alphas": {
                ratio_key(r): [float(a) for a in alphas[r]]
                for r in self.settings.l1_ratios
            },
            "inner_c": {
                ratio_key(r): [None if np.isnan(c) else float(c) for c in mean_c[r]]
                for r in self.settings.l1_ratios
            },
            "n_inner_scored": int(np.isfinite(chosen).sum()),
            "n_inner_failed": int(sum(int(np.isnan(g).sum()) for g in fold_c.values())),
            "warnings": {"path": path_log.as_dict(), "inner": inner_log.as_dict()},
        }

    def fit(self, train: FoldData, params: Mapping[str, Any], seed: int) -> CoxnetFit:
        """Refit on ``train`` along the path down to the chosen α.

        ``seed`` is unused. ``train`` is the outer train fold, or an inner
        train fold for the stored inner predictions (the outer path is then
        reused, as in the tuning).
        """
        del seed
        ratio = float(params["l1_ratio"])
        k = int(params["alpha_index"])
        path_alphas = [float(a) for a in params["alphas"][ratio_key(ratio)]]
        if not 0 <= k < len(path_alphas) or path_alphas[k] != float(params["alpha"]):
            raise ValueError("The chosen alpha is not at alpha_index of its path.")
        X = _fold_matrix(train, "coxnet fit")
        x = X.to_numpy(dtype=np.float64)
        path = fit_coxnet_path(
            x, train.y, ratio, self.settings, alphas=path_alphas[: k + 1]
        )
        coef = np.ascontiguousarray(path.coef[:, -1])
        offset = float(path.offset[-1])
        eta = np.asarray(x @ coef - offset, dtype=np.float64)
        if train.event is None or train.time is None:
            raise RuntimeError("coxnet fit: the train fold carries no outcomes.")
        times, hazard = breslow_baseline(eta, train.event, train.time)
        return CoxnetFit(
            features=tuple(str(c) for c in X.columns),
            coef=coef,
            offset=offset,
            l1_ratio=ratio,
            alpha=float(path.alphas[-1]),
            alpha_index=k,
            hazard_times=times,
            cum_baseline_hazard=hazard,
            deviance_ratio=float(path.deviance_ratio[-1]),
            train_lp_sd=float(np.std(eta)),
            train_lp_max_abs=float(np.max(np.abs(eta))),
            warnings=path.warnings,
        )

    def predict_risk(self, model: CoxnetFit, test: FoldData) -> FloatArray:
        """Linear predictor of the elastic net (higher = higher hazard)."""
        return model.linear_predictor(_fold_matrix(test, "coxnet predict"))

    def predict_survival(
        self, model: CoxnetFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x) with Breslow's baseline of the train fold."""
        return breslow_survival(
            model.hazard_times,
            model.cum_baseline_hazard,
            self.predict_risk(model, test),
            times,
        )

    def artifacts(self, model: CoxnetFit, train: FoldData) -> dict[str, pd.DataFrame]:
        """Non-zero coefficients (``coef``) and the fitted state (``fit``)."""
        del train
        return {"coef": model.coefficients(), "fit": model.summary()}


# -----------------------------------------------------------------------------
# A Cox ridge head on train-standardized inputs, and PCA + Cox
# (arm `pca_cox`).
# -----------------------------------------------------------------------------

#: Numbers of principal components of the grid (preregistered).
PCA_COMPONENTS: tuple[int, ...] = (8, 16, 32, 64)
#: LAPACK's full economy SVD: exact, deterministic for a fixed number of
#: threads, and the first k components do not depend on how many are
#: requested.
PCA_SVD_SOLVER: str = "full"
#: The ridge grid of every Cox ridge head (preregistered: 12 α from 0.01 to
#: 3,000, as the clinical model). Scripts pass
#: ``baseline.ridge_alphas``, which holds the same values; this is the default
#: of :class:`PcaCoxSettings`.
COX_RIDGE_ALPHAS: tuple[float, ...] = (
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
    3000.0,
)


def standardize_on_train(
    Z: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Mean and scale of a train matrix, as scikit-learn's ``StandardScaler``.

    The scale is the standard deviation with ``ddof = 0``; a constant column
    gets scale 1 (it then stays constant instead of dividing by zero).

    Args:
        Z: Train matrix (patients × inputs).

    Returns:
        ``(mean, scale)``, one value per column.
    """
    z = np.asarray(Z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError("Z must be a non-empty 2-D matrix.")
    mean = z.mean(axis=0)
    scale = z.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)


#: Name of the Cox ridge solver (part of the arms' identity in the store).
COX_RIDGE_SOLVER: str = "newton_breslow_v1"
#: Newton iterations before the solver warns that it stopped early.
COX_NEWTON_MAX_ITER: int = 100
#: Converged once the Newton decrement gᵀH⁻¹g falls below this share of
#: max(1, |loss|), or once a full step changes no coefficient by more than
#: ``COX_NEWTON_STEP_TOL`` × max(1, max |θ|).
COX_NEWTON_DECREMENT_TOL: float = 1e-20
COX_NEWTON_STEP_TOL: float = 1e-10
#: Below this many machine epsilons of |loss| a decrease is lost in rounding,
#: so the solver takes the full Newton step without a line search.
_COX_ROUNDING_EPS: float = 1e3 * float(np.finfo(np.float64).eps)
#: Armijo sufficient-decrease constant and the smallest step of the search.
_COX_ARMIJO: float = 1e-4
_COX_MIN_STEP: float = 2.0**-40


class CoxRidgeProblem:
    """Ridge-penalized Breslow partial likelihood of one train fold.

    The objective is −ℓ(β) + ½α‖β‖², with ℓ Breslow's partial log-likelihood
    (tied times share their risk set): the same optimum as scikit-survival's
    ``CoxPHSurvivalAnalysis(alpha)``, which divides both terms by the number
    of patients. It is minimized by Newton's method with an exact Hessian
    (:meth:`solve`), on these numerics:

    * risk-set sums are computed in log space (reverse cumulative
      log-sum-exp) and the risk-set means through the matrix
      P[k, j] = exp(η_j − log Σ_{i ∈ R_k} exp η_i), whose entries are at most
      1, so a wide linear predictor never overflows or loses a late risk set;
    * with more inputs than patients the problem is solved exactly in the
      row space of the inputs: with the thin SVD Z = USVᵀ, β = Vθ and the
      design is US (n × n). The ridge optimum lies in that space (any part
      of β orthogonal to it leaves Zβ unchanged and only adds penalty), so a
      Newton step costs O(n³) instead of O(np²).

    Args:
        Z: Standardized train inputs (patients × inputs).
        event: Event indicators.
        time: Event or censoring times.

    Raises:
        ValueError: On inconsistent or non-finite inputs, or no event.
    """

    def __init__(
        self, Z: npt.ArrayLike, event: npt.ArrayLike, time: npt.ArrayLike
    ) -> None:
        z = np.asarray(Z, dtype=np.float64)
        events = np.asarray(event).astype(bool)
        times = np.asarray(time, dtype=np.float64)
        if z.ndim != 2 or z.shape[0] != events.shape[0] or events.shape != times.shape:
            raise ValueError("Z, event and time must describe the same patients.")
        if z.shape[0] < 2 or not (np.isfinite(z).all() and np.isfinite(times).all()):
            raise ValueError("Z and time must be finite, with at least 2 patients.")
        if not events.any():
            raise ValueError("The Cox partial likelihood needs at least one event.")
        order = np.argsort(times, kind="mergesort")
        x = z[order]
        n, p = x.shape
        self.n_inputs: int = int(p)
        self.basis: FloatArray | None
        if p > n:
            u, s, vt = np.linalg.svd(x, full_matrices=False)
            self.design: FloatArray = np.ascontiguousarray(u * s)
            self.basis = np.ascontiguousarray(vt.T)
        else:
            self.design = np.ascontiguousarray(x)
            self.basis = None
        sorted_events = events[order]
        _, first = np.unique(times[order], return_index=True)
        counts = np.add.reduceat(sorted_events.astype(np.float64), first)
        keep = counts > 0
        #: First sorted position of the risk set of each event time, and the
        #: number of events at that time (Breslow).
        self.first: npt.NDArray[np.int64] = first[keep].astype(np.int64)
        self.n_events: FloatArray = counts[keep]
        self.event_sum: FloatArray = self.design[sorted_events].sum(axis=0)
        self._inside = np.arange(n)[None, :] >= self.first[:, None]

    @property
    def dim(self) -> int:
        """Number of unknowns of the Newton system (≤ the number of patients)."""
        return int(self.design.shape[1])

    def _log_risk(self, eta: FloatArray) -> FloatArray:
        # log Σ_{i ≥ j} exp(η_i) at each event time's first position.
        return np.logaddexp.accumulate(eta[::-1])[::-1][self.first]

    def objective(self, theta: FloatArray, alpha: float) -> float:
        """−ℓ + ½α‖θ‖² (``inf`` if not finite)."""
        eta = self.design @ theta
        value = (
            -float(self.event_sum @ theta)
            + float(self.n_events @ self._log_risk(eta))
            + 0.5 * alpha * float(theta @ theta)
        )
        return value if np.isfinite(value) else float("inf")

    def derivatives(
        self, theta: FloatArray, alpha: float
    ) -> tuple[float, FloatArray, FloatArray]:
        """Objective, gradient and Hessian at θ."""
        x = self.design
        eta = x @ theta
        log_risk = self._log_risk(eta)
        exponent = np.where(self._inside, eta[None, :] - log_risk[:, None], -np.inf)
        weights = np.exp(exponent)
        means = weights @ x
        value = (
            -float(self.event_sum @ theta)
            + float(self.n_events @ log_risk)
            + 0.5 * alpha * float(theta @ theta)
        )
        gradient = -self.event_sum + self.n_events @ means + alpha * theta
        row_weight = self.n_events @ weights
        hessian = (x * row_weight[:, None]).T @ x - (
            means * self.n_events[:, None]
        ).T @ means
        hessian[np.diag_indices_from(hessian)] += alpha
        return value, gradient, hessian

    def solve(
        self,
        alpha: float,
        init: FloatArray | None = None,
        max_iter: int = COX_NEWTON_MAX_ITER,
    ) -> tuple[FloatArray, int, bool]:
        """Minimize the objective by damped Newton.

        Each step solves Hδ = −g by Cholesky. A step whose predicted
        decrease is above the rounding of the loss must pass Armijo's test
        (halving otherwise); below it the full step is taken, since there the
        solver is in Newton's quadratic phase and the loss can no longer
        tell a better point from a worse one. The solver stops after the
        step on which the decrement or the step itself becomes negligible
        (:data:`COX_NEWTON_DECREMENT_TOL`, :data:`COX_NEWTON_STEP_TOL`).

        Args:
            alpha: Ridge strength (positive).
            init: Starting θ (a warm start); zeros by default.
            max_iter: Iterations before giving up.

        Returns:
            ``(theta, n_iter, converged)``. Not converging (or a line search
            that cannot decrease the loss) also emits a ``ConvergenceWarning``.
        """
        if not (np.isfinite(alpha) and alpha > 0.0):
            raise ValueError("The ridge strength must be positive and finite.")
        theta = (
            np.zeros(self.dim)
            if init is None
            else np.array(init, dtype=np.float64).reshape(self.dim)
        )
        for iteration in range(1, int(max_iter) + 1):
            value, gradient, hessian = self.derivatives(theta, alpha)
            step = -cho_solve(cho_factor(hessian, check_finite=False), gradient)
            decrement = -float(gradient @ step)
            scale = max(1.0, abs(value))
            negligible = decrement <= COX_NEWTON_DECREMENT_TOL * scale or float(
                np.max(np.abs(step))
            ) <= COX_NEWTON_STEP_TOL * max(1.0, float(np.max(np.abs(theta))))
            if negligible or decrement <= _COX_ROUNDING_EPS * scale:
                theta = theta + step
                if negligible:
                    return theta, iteration, True
                continue
            length = 1.0
            while True:
                candidate = theta + length * step
                if (
                    self.objective(candidate, alpha)
                    <= value - _COX_ARMIJO * length * decrement
                ):
                    break
                length *= 0.5
                if length < _COX_MIN_STEP:
                    warnings.warn(
                        "Cox ridge Newton: the line search could not decrease "
                        "the loss.",
                        ConvergenceWarning,
                        stacklevel=2,
                    )
                    return theta, iteration, False
            theta = candidate
        warnings.warn(
            f"Cox ridge Newton: no convergence in {int(max_iter)} iterations.",
            ConvergenceWarning,
            stacklevel=2,
        )
        return theta, int(max_iter), False

    def coefficients(self, theta: FloatArray) -> FloatArray:
        """β of the original (standardized) inputs from the solution θ."""
        if self.basis is None:
            return np.asarray(theta, dtype=np.float64)
        return np.asarray(self.basis @ theta, dtype=np.float64)


@dataclass(frozen=True)
class CoxRidgeFit:
    """A Cox ridge model on inputs standardized with its train fold.

    The head shared by the representation arms (``pca_cox``, ``pc1_cox`` and
    the autoencoder arms): inputs z-scored with the train mean
    and standard deviation, the Cox ridge with strength α (penalty ½α‖β‖²,
    Breslow ties; scikit-survival's ``CoxPHSurvivalAnalysis`` optimum) found
    by :class:`CoxRidgeProblem` (scikit-survival's own solver took
    7–210 s per fit at ~600 inputs), and Breslow's baseline of the train fold
    computed with :func:`breslow_baseline`.

    Attributes:
        coef: Coefficients per train standard deviation of each input.
        mean: Train mean of each input.
        scale: Train standard deviation of each input (``ddof = 0``).
        alpha: Ridge strength.
        hazard_times: Distinct train times of Breslow's baseline.
        cum_baseline_hazard: H₀ at those times.
        train_lp_sd: Standard deviation of the train linear predictor.
        train_lp_max_abs: Largest |linear predictor| on the train fold.
        warnings: Warnings raised by the fit, recorded (never filtered).
        n_iter: Newton iterations of the fit.
    """

    coef: FloatArray
    mean: FloatArray
    scale: FloatArray
    alpha: float
    hazard_times: FloatArray
    cum_baseline_hazard: FloatArray
    train_lp_sd: float
    train_lp_max_abs: float
    warnings: WarningLog
    n_iter: int = 0

    def linear_predictor(self, Z: npt.ArrayLike) -> FloatArray:
        """η = ((z − mean) / scale)ᵀβ (higher = higher hazard; mean 0 on train).

        Raises:
            ValueError: If the number of inputs differs from the train fold's.
        """
        z = np.asarray(Z, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != self.coef.shape[0]:
            raise ValueError(
                f"Expected {self.coef.shape[0]} inputs, got shape {z.shape}."
            )
        return np.asarray(((z - self.mean) / self.scale) @ self.coef, np.float64)

    def survival(self, Z: npt.ArrayLike, times: Sequence[float]) -> FloatArray:
        """Ŝ(t | z) with Breslow's baseline of the train fold."""
        return breslow_survival(
            self.hazard_times,
            self.cum_baseline_hazard,
            self.linear_predictor(Z),
            times,
        )


def fit_cox_ridge_path(
    Z: npt.ArrayLike,
    event: npt.ArrayLike,
    time: npt.ArrayLike,
    alphas: Sequence[float],
) -> list[CoxRidgeFit]:
    """Fit the Cox ridge at several α on the same train-standardized inputs.

    The inputs are standardized and the problem (sorting, risk sets, the
    row-space basis) built once; the α are solved from the largest down,
    each warm-started at the previous solution. The optimum of each α is
    unique, so the warm start changes only the number of iterations: every
    fit equals :func:`fit_cox_ridge` at the same α up to the solver's
    tolerance.

    Args:
        Z: Train inputs (patients × inputs).
        event: Event indicators of the same patients.
        time: Their event or censoring times, in days.
        alphas: Ridge strengths (positive), in any order.

    Returns:
        One :class:`CoxRidgeFit` per α, in the order of ``alphas``.

    Raises:
        ValueError: On inconsistent inputs or a non-positive α; ``LinAlgError``
            (a ``ValueError``) if a Newton system cannot be factored.
    """
    values = [float(a) for a in alphas]
    if not values or any(not (np.isfinite(a) and a > 0.0) for a in values):
        raise ValueError("The ridge strengths must be positive and finite.")
    z = np.asarray(Z, dtype=np.float64)
    events = np.asarray(event).astype(bool)
    times = np.asarray(time, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != events.shape[0] or events.shape != times.shape:
        raise ValueError("Z, event and time must describe the same patients.")
    if not np.isfinite(z).all():
        raise ValueError("Z must be finite.")
    mean, scale = standardize_on_train(z)
    z_std = (z - mean) / scale
    problem = CoxRidgeProblem(z_std, events, times)
    fits: dict[int, CoxRidgeFit] = {}
    theta: FloatArray | None = None
    for position in sorted(range(len(values)), key=lambda i: -values[i]):
        alpha = values[position]
        log = WarningLog()
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            theta, n_iter, _ = problem.solve(alpha, init=theta)
        log.add(records)
        coef = problem.coefficients(theta)
        eta = np.asarray(z_std @ coef, dtype=np.float64)
        hazard_times, hazard = breslow_baseline(eta, events, times)
        fits[position] = CoxRidgeFit(
            coef=coef,
            mean=mean,
            scale=scale,
            alpha=alpha,
            hazard_times=hazard_times,
            cum_baseline_hazard=hazard,
            train_lp_sd=float(np.std(eta)),
            train_lp_max_abs=float(np.max(np.abs(eta))),
            warnings=log,
            n_iter=int(n_iter),
        )
    return [fits[i] for i in range(len(values))]


def fit_cox_ridge(
    Z: npt.ArrayLike,
    event: npt.ArrayLike,
    time: npt.ArrayLike,
    alpha: float,
) -> CoxRidgeFit:
    """Fit a Cox ridge model on train-standardized inputs.

    The optimum of scikit-survival's ``CoxPHSurvivalAnalysis(alpha)`` (½α‖β‖²,
    Breslow ties) on inputs z-scored with the train fold, found by
    :class:`CoxRidgeProblem` from β = 0. Every warning of the fit is recorded
    in the result (:class:`WarningLog`); the solver's own
    ``ConvergenceWarning`` counts as ``convergence``.

    Args:
        Z: Train inputs (patients × inputs): principal-component scores,
            pathway scores or latents.
        event: Event indicators of the same patients.
        time: Their event or censoring times, in days.
        alpha: Ridge strength (positive).

    Returns:
        The fitted :class:`CoxRidgeFit`.

    Raises:
        ValueError: On inconsistent inputs, a non-positive α or no event;
            ``LinAlgError`` (a ``ValueError``) if a Newton system cannot be
            factored.
    """
    return fit_cox_ridge_path(Z, event, time, [alpha])[0]


def ridge_heads(
    Z: npt.ArrayLike,
    event: npt.ArrayLike,
    time: npt.ArrayLike,
    alphas: Sequence[float],
) -> list[CoxRidgeFit | None]:
    """The Cox ridge at every α of a tuning grid, ``None`` where a fit fails.

    :func:`fit_cox_ridge_path` with the failure rule of the tuning loops: if
    the path raises (a ``ValueError`` or ``ArithmeticError``), every α is
    refitted alone, so one failing α does not take the others with it.
    """
    try:
        return list(fit_cox_ridge_path(Z, event, time, alphas))
    except (ValueError, ArithmeticError):
        pass
    heads: list[CoxRidgeFit | None] = []
    for alpha in alphas:
        try:
            heads.append(fit_cox_ridge(Z, event, time, alpha))
        except (ValueError, ArithmeticError):
            heads.append(None)
    return heads


@dataclass(frozen=True)
class PrincipalComponents:
    """The leading principal components of a train proteome.

    Attributes:
        features: Protein columns, in the order of ``mean`` and of the
            columns of ``components``.
        mean: Train mean of each protein (≈ 0 after the fold z-score).
        components: Right singular vectors, shape ``(k, n_features)``, sign
            as scikit-learn fixes it (``svd_flip``).
        explained_variance_ratio: Share of the train variance of each
            component (over every component of the SVD).
    """

    features: tuple[str, ...]
    mean: FloatArray
    components: FloatArray
    explained_variance_ratio: FloatArray

    @property
    def n_components(self) -> int:
        """Number of components kept."""
        return int(self.components.shape[0])

    def scores(self, X: pd.DataFrame, k: int | None = None) -> FloatArray:
        """Scores (x − mean)·v_j of the first ``k`` components.

        The same expression in tuning and refit, so scores of the first k
        components of a larger fit are bit for bit those of a fit with k.

        Raises:
            ValueError: If the columns differ from the train fold's, or ``k``
                exceeds the components kept.
        """
        if tuple(str(c) for c in X.columns) != self.features:
            raise ValueError(
                "The proteome columns differ from those of the train fold "
                f"({X.shape[1]} columns against {len(self.features)})."
            )
        n = self.n_components if k is None else int(k)
        if not 1 <= n <= self.n_components:
            raise ValueError(f"k must be in [1, {self.n_components}], got {n}.")
        x = X.to_numpy(dtype=np.float64)
        return np.asarray((x - self.mean) @ self.components[:n].T, dtype=np.float64)


def fit_pca(X: pd.DataFrame, n_components: int) -> PrincipalComponents:
    """PCA of a train proteome by scikit-learn's full SVD (float64).

    Args:
        X: Train proteome (patients × proteins) from the fold pipeline.
        n_components: Components kept, at most ``min(n_patients, n_proteins)``.

    Returns:
        The fitted :class:`PrincipalComponents`.

    Raises:
        ValueError: If the matrix is not finite or ``n_components`` is out of
            range (a configuration error, never a fold to skip).
    """
    x = X.to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("The proteome must be finite (NaN-free) for PCA.")
    k = int(n_components)
    if not 1 <= k <= min(x.shape):
        raise ValueError(
            f"n_components must be in [1, {min(x.shape)}] for a {x.shape[0]} × "
            f"{x.shape[1]} matrix, got {k}."
        )
    pca = PCA(n_components=k, svd_solver=PCA_SVD_SOLVER).fit(x)
    return PrincipalComponents(
        features=tuple(str(c) for c in X.columns),
        mean=np.asarray(pca.mean_, dtype=np.float64),
        components=np.ascontiguousarray(pca.components_, dtype=np.float64),
        explained_variance_ratio=np.asarray(
            pca.explained_variance_ratio_, dtype=np.float64
        ),
    )


@dataclass(frozen=True)
class PcaCoxSettings:
    """Search space of the ``pca_cox`` arm.

    Attributes:
        n_components: Numbers of components k, in grid order (ties of the
            mean inner C go to the first, the smallest).
        alphas: Ridge strengths of the Cox head, in grid order (ties go to
            the first, the smallest, as in :func:`best_alpha`).
    """

    n_components: tuple[int, ...] = PCA_COMPONENTS
    alphas: tuple[float, ...] = COX_RIDGE_ALPHAS

    def __post_init__(self) -> None:
        ks = tuple(int(k) for k in self.n_components)
        alphas = tuple(float(a) for a in self.alphas)
        object.__setattr__(self, "n_components", ks)
        object.__setattr__(self, "alphas", alphas)
        if not ks or any(k < 1 for k in ks):
            raise ValueError("The numbers of components must be positive.")
        if list(ks) != sorted(set(ks)):
            raise ValueError("The numbers of components must increase strictly.")
        if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
            raise ValueError("Ridge strengths must be positive and finite.")
        if len(set(alphas)) != len(alphas):
            raise ValueError("The alpha grid repeats a value.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity in the store)."""
        return {"n_components": list(self.n_components), "alphas": list(self.alphas)}

    @classmethod
    def from_config(
        cls, block: Mapping[str, Any], alphas: Sequence[float]
    ) -> PcaCoxSettings:
        """Settings from ``baseline.pca_cox`` and ``baseline.ridge_alphas``."""
        return cls(
            n_components=tuple(int(k) for k in block["n_components"]),
            alphas=tuple(float(a) for a in alphas),
        )


@dataclass(frozen=True)
class PcaCoxFit:
    """PCA + Cox ridge of one fold at its chosen (k, α).

    Attributes:
        pca: The first k components of the train fold.
        head: The Cox ridge on their train-standardized scores.
        k: Number of components.
        alpha_index: Position of α in the ridge grid.
    """

    pca: PrincipalComponents
    head: CoxRidgeFit
    k: int
    alpha_index: int

    def linear_predictor(self, X: pd.DataFrame) -> FloatArray:
        """η of the Cox head on the component scores of ``X``."""
        return self.head.linear_predictor(self.pca.scores(X, self.k))

    def lp_shares(self) -> FloatArray:
        """Share of the train variance of η carried by each component.

        Standardized principal-component scores are uncorrelated with unit
        variance on the train fold, so var(η) = Σβ_j² and component j carries
        β_j² / Σβ_l².
        """
        squares = self.head.coef**2
        total = float(squares.sum())
        if total <= 0.0:
            return np.zeros_like(squares)
        return np.asarray(squares / total, dtype=np.float64)

    def coefficients(self) -> pd.DataFrame:
        """One row per component: ``component`` (1-based), ``coef`` (per
        train sd of its score), ``score_sd``, ``explained_variance_ratio`` and
        ``lp_share``."""
        return pd.DataFrame(
            {
                "component": np.arange(1, self.k + 1, dtype=np.int64),
                "coef": self.head.coef,
                "score_sd": self.head.scale,
                "explained_variance_ratio": self.pca.explained_variance_ratio[: self.k],
                "lp_share": self.lp_shares(),
            }
        )

    def summary(self) -> pd.DataFrame:
        """One row with the fitted state of the fold (aggregates only)."""
        ratio = self.pca.explained_variance_ratio
        return pd.DataFrame(
            [
                {
                    "k": self.k,
                    "alpha": self.head.alpha,
                    "alpha_index": self.alpha_index,
                    "var_pc1": float(ratio[0]),
                    "var_k": float(ratio[: self.k].sum()),
                    "lp_share_pc1": float(self.lp_shares()[0]),
                    "train_lp_sd": self.head.train_lp_sd,
                    "train_lp_max_abs": self.head.train_lp_max_abs,
                    "newton_iter": self.head.n_iter,
                    **{
                        f"warn_{kind}": self.head.warnings.counts[kind]
                        for kind in WARNING_KINDS
                    },
                }
            ]
        )


class PcaCoxArm:
    """PCA + Cox ridge on the 7,005 proteins (arm ``pca_cox``).

    In each outer fold:

    1. each inner fold fits a PCA on its inner train proteome (the fold
       pipeline's, z-scored on inner train) with the largest k of the grid;
       for every k its first k scores are standardized on inner train and
       enter a Cox ridge at every α, scored by the validation C-index;
    2. (k, α) is chosen by the mean inner C (:func:`best_grid_point`; ties:
       smaller k, then smaller α);
    3. the PCA with the chosen k and the Cox ridge are refitted on the outer
       train fold and give the test linear predictor, plus Breslow's survival
       from the train fold.

    No outcome reaches the PCA, which only sees the train proteome; the
    outcome enters the Cox head and the choice of (k, α). Deterministic: no
    seeds, no masks, no clinical covariate.

    Args:
        settings: The (k, α) grid.
        name: Store name of the arm.
    """

    uses_proteomics: bool = True

    def __init__(
        self, settings: PcaCoxSettings | None = None, *, name: str = "pca_cox"
    ) -> None:
        self.settings = PcaCoxSettings() if settings is None else settings
        self.name: str = name
        #: Identifies the arm in the store: a store is never merged across
        #: other grids or library versions.
        self.config: dict[str, Any] = {
            "model": "pca_cox_ridge",
            "selection": "mean_inner_c",
            "pca": "train_fold",
            "svd_solver": PCA_SVD_SOLVER,
            "standardize": "train_mean_sd_ddof0",
            "breslow": "stable_reverse_cumsum",
            "cox_solver": COX_RIDGE_SOLVER,
            "sklearn_version": str(sklearn.__version__),
            "sksurv_version": str(sksurv.__version__),
            **self.settings.as_config(),
        }

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Choose (k, α) by the mean inner validation C-index.

        Args:
            train: The outer train fold (only checked for a proteome).
            inner_folds: Its inner splits, each preprocessed on inner train.
            rng: Unused (the search is a deterministic grid).

        Returns:
            ``k``, ``alpha`` and ``alpha_index`` (the choice); ``inner_c``
            (k → the mean inner C of every α, ``None`` where no inner fold
            could be scored); ``n_inner_scored`` (inner folds scored at the
            chosen point); ``n_inner_failed`` (NaN cells of the k × α ×
            inner-fold grid); ``warnings`` (counts over every inner fit).
        """
        del rng
        _fold_matrix(train, "pca_cox tune")
        ks = self.settings.n_components
        alphas = self.settings.alphas
        log = WarningLog()
        # fold_c[k][j, a]: validation C of inner fold j at the a-th alpha.
        fold_c = {k: np.full((len(inner_folds), len(alphas)), np.nan) for k in ks}
        for j, fold in enumerate(inner_folds):
            X_tr = _fold_matrix(fold.train, "pca_cox tune")
            X_val = _fold_matrix(fold.val, "pca_cox tune")
            if fold.train.event is None or fold.train.time is None:
                raise RuntimeError("pca_cox tune: an inner train fold has no outcomes.")
            # Outside the try: a k beyond the inner train size is a
            # configuration error, not a fold to skip.
            pca = fit_pca(X_tr, max(ks))
            y_val = fold.val.y
            for k in ks:
                s_tr = pca.scores(X_tr, k)
                s_val = pca.scores(X_val, k)
                heads = ridge_heads(s_tr, fold.train.event, fold.train.time, alphas)
                for a, head in enumerate(heads):
                    # The failures of the clinical arms: a fit that fails or a
                    # fold that cannot be scored stays NaN and is counted.
                    if head is None:
                        continue
                    log.merge(head.warnings)
                    try:
                        fold_c[k][j, a] = concordance(
                            y_val, head.linear_predictor(s_val)
                        )
                    except (NoComparablePairException, ValueError):
                        # ValueError: scikit-survival refuses a validation
                        # fold in which every patient is censored.
                        continue

        mean_c: dict[float, list[float]] = {}
        for k, grid in fold_c.items():
            mean_c[float(k)] = [
                score_alpha(alphas[a], grid[:, a].tolist()).mean_cindex
                for a in range(len(alphas))
            ]
        choice = best_grid_point([float(k) for k in ks], mean_c)
        k_chosen = int(choice.l1_ratio)
        chosen = fold_c[k_chosen][:, choice.alpha_index]
        return {
            "k": k_chosen,
            "alpha": float(alphas[choice.alpha_index]),
            "alpha_index": int(choice.alpha_index),
            "inner_c": {
                str(k): [None if np.isnan(c) else float(c) for c in mean_c[float(k)]]
                for k in ks
            },
            "n_inner_scored": int(np.isfinite(chosen).sum()),
            "n_inner_failed": int(sum(int(np.isnan(g).sum()) for g in fold_c.values())),
            "warnings": log.as_dict(),
        }

    def fit(self, train: FoldData, params: Mapping[str, Any], seed: int) -> PcaCoxFit:
        """Refit the PCA with the chosen k and the Cox ridge on ``train``.

        ``seed`` is unused. ``train`` is the outer train fold, or an inner
        train fold for the stored inner predictions.
        """
        del seed
        k = int(params["k"])
        index = int(params["alpha_index"])
        alphas = self.settings.alphas
        if k not in self.settings.n_components:
            raise ValueError(
                f"k = {k} is not in the grid {self.settings.n_components}."
            )
        if not 0 <= index < len(alphas) or alphas[index] != float(params["alpha"]):
            raise ValueError("The chosen alpha is not at alpha_index of the grid.")
        if train.event is None or train.time is None:
            raise RuntimeError("pca_cox fit: the train fold carries no outcomes.")
        X = _fold_matrix(train, "pca_cox fit")
        pca = fit_pca(X, k)
        head = fit_cox_ridge(pca.scores(X, k), train.event, train.time, alphas[index])
        return PcaCoxFit(pca=pca, head=head, k=k, alpha_index=index)

    def predict_risk(self, model: PcaCoxFit, test: FoldData) -> FloatArray:
        """Linear predictor of the Cox head (higher = higher hazard)."""
        return model.linear_predictor(_fold_matrix(test, "pca_cox predict"))

    def predict_survival(
        self, model: PcaCoxFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x) with Breslow's baseline of the train fold."""
        scores = model.pca.scores(_fold_matrix(test, "pca_cox predict"), model.k)
        return model.head.survival(scores, times)

    def artifacts(self, model: PcaCoxFit, train: FoldData) -> dict[str, pd.DataFrame]:
        """Cox coefficient per component (``coef``) and the fitted state (``fit``)."""
        del train
        return {"coef": model.coefficients(), "fit": model.summary()}


# -----------------------------------------------------------------------------
# PC1 per pathway + Cox ridge (arm ``pc1_cox``).
# -----------------------------------------------------------------------------

#: Principal components of the dense block (the proteins without a pathway)
#: that ``pc1_cox`` adds to the node scores.
PC1_DENSE_COMPONENTS: int = 16
#: The expert mask of the H1 contrast.
EXPERT_MASK: str = "expert_tau1"
#: Name of the sign rule of each node's first component (in the config).
PC1_SIGN_RULE: str = "loadings_sum_positive"
#: |Σ v_j| below this (for a unit vector) leaves the sign to the largest
#: loading, which is then made positive (the sum is too close to 0 to decide).
_PC1_SIGN_TOL: float = 1e-10
IntArray = npt.NDArray[np.int64]


def read_mask_manifest(masks_dir: str | Path) -> dict[str, str]:
    """``file → sha256`` of ``manifest.csv`` in the mask folder."""
    path = Path(masks_dir) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"Mask manifest not found: {path}.")
    frame = pd.read_csv(path)
    return {str(f): str(s) for f, s in zip(frame["file"], frame["sha256"], strict=True)}


def read_checked_file(
    masks_dir: str | Path, file: str, manifest: Mapping[str, str]
) -> Path:
    """Path of a mask-folder file whose sha256 equals its manifest entry.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If it is not in the manifest or its sha256 differs.
    """
    path = Path(masks_dir) / file
    if not path.exists():
        raise FileNotFoundError(f"Mask file not found: {path}.")
    if file not in manifest:
        raise ValueError(f"{file} is not in the mask manifest.")
    if sha256_file(path) != manifest[file]:
        raise ValueError(f"{file}: sha256 differs from the mask manifest.")
    return path


def node_pc1(block: npt.ArrayLike) -> tuple[FloatArray, float]:
    """First principal direction of one node on its train block.

    The first right singular vector of the node's (train z-scored) block,
    with its sign fixed so that the loadings sum to a positive number; if the
    sum is within 1e-10 of zero the largest loading is made positive instead.
    The z-scored train block has columns of mean ≈ 0, so this is the node's
    first principal component.

    It is computed as the top eigenvector of the smaller Gram matrix of the
    block (XᵀX, or XXᵀ mapped back through Xᵀ when the node has more proteins
    than patients): the same vector as the SVD (to ~1e-12 on these blocks,
    tested), 2.5 times faster on the 576 nodes of a fold.

    Args:
        block: Train matrix of the node's proteins (patients × proteins).

    Returns:
        ``(v, share)``: the unit loading vector and the share of the block's
        variance on it (s₁² / Σ s², the node's coherence h_j, as in
        :func:`tfm.evaluation.dominant_axis.node_coherence`).
    """
    x = np.asarray(block, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("A node block must be 2-D with at least one protein.")
    n_rows, n_cols = x.shape
    if n_cols <= n_rows:
        values, vectors = np.linalg.eigh(x.T @ x)
        v = np.array(vectors[:, -1], dtype=np.float64)
    else:
        values, vectors = np.linalg.eigh(x @ x.T)
        v = np.asarray(x.T @ vectors[:, -1], dtype=np.float64)
        norm = float(np.linalg.norm(v))
        v = v / norm if norm > 0.0 else np.full(n_cols, 1.0 / np.sqrt(n_cols))
    total = float(v.sum())
    if abs(total) > _PC1_SIGN_TOL:
        sign = 1.0 if total > 0.0 else -1.0
    else:
        sign = 1.0 if v[int(np.argmax(np.abs(v)))] > 0.0 else -1.0
    energy = float(np.sum(x * x))
    top = max(float(values[-1]), 0.0)
    share = top / energy if energy > 0.0 else float("nan")
    return v * sign, share


@dataclass(frozen=True)
class PathwayPC1Transform:
    """Node and dense-block scores fitted on one train fold.

    Attributes:
        n_features: Proteins of the input matrix (rows of the mask).
        loadings: Sparse ``(n_features, K)`` matrix with each node's PC1
            loadings at its proteins (zero elsewhere).
        coherence: Share of each node's train variance on its PC1.
        dense_rows: Column positions of the dense block (``unassigned_rows``).
        dense: Its first principal components on the train fold.
    """

    n_features: int
    loadings: sparse.csc_matrix
    coherence: FloatArray
    dense_rows: IntArray
    dense: PrincipalComponents

    @property
    def n_nodes(self) -> int:
        """Number of pathway nodes K."""
        return int(self.loadings.shape[1])

    def scores(self, X: pd.DataFrame) -> FloatArray:
        """``[X[:, P_j] v_j for each node, dense-block PC scores]``, float64."""
        x = X.to_numpy(dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} proteins, got shape {x.shape}."
            )
        nodes = np.asarray((self.loadings.T @ x.T).T, dtype=np.float64)
        block = x[:, self.dense_rows]
        dense = (block - self.dense.mean) @ self.dense.components.T
        return np.ascontiguousarray(np.hstack([nodes, dense]), dtype=np.float64)


def fit_pathway_pc1(
    X: pd.DataFrame,
    mask: Any,
    dense_rows: npt.ArrayLike,
    n_dense: int = PC1_DENSE_COMPONENTS,
    *,
    dense: PrincipalComponents | None = None,
) -> PathwayPC1Transform:
    """Fit every node's PC1 and the dense block's PCs on a train proteome.

    Args:
        X: Train proteome of the fold pipeline (patients × 7,005 proteins, in
            the row order of the mask files).
        mask: Boolean ``(proteins × K)`` mask (expert or control), sparse or
            dense.
        dense_rows: The dense block's protein positions (empty rows of every
            mask).
        n_dense: Principal components kept from the dense block.
        dense: The dense block's PCA of this same ``X``, if already fitted
            (it is the same for every mask: the arm reuses it).

    Returns:
        The fitted :class:`PathwayPC1Transform`.

    Raises:
        ValueError: On a size mismatch, a non-finite proteome, a node without
            proteins, a dense-block protein that belongs to a node, or a
            ``dense`` of another shape.
    """
    x = X.to_numpy(dtype=np.float64)
    m = sparse.csc_matrix(mask, dtype=bool)
    m.sort_indices()
    if x.ndim != 2 or m.shape[0] != x.shape[1]:
        raise ValueError(
            f"The mask has {m.shape[0]} rows but the proteome {x.shape[1]} columns."
        )
    if not np.isfinite(x).all():
        raise ValueError("The proteome must be finite (NaN-free).")
    rows = np.sort(np.asarray(dense_rows, dtype=np.int64).ravel())
    degrees = np.asarray(m.sum(axis=1)).ravel()
    if np.any(degrees[rows] > 0):
        raise ValueError("A dense-block protein belongs to a node of the mask.")
    loadings: list[FloatArray] = []
    coherence = np.empty(m.shape[1], dtype=np.float64)
    # Column-major copy: each node's block is then a gather of contiguous
    # columns (a row-major gather was a third of the time of a fold).
    columns = np.asfortranarray(x)
    for j in range(m.shape[1]):
        members = m.indices[m.indptr[j] : m.indptr[j + 1]]
        if members.size == 0:
            raise ValueError(f"Node {j} of the mask has no protein.")
        v, coherence[j] = node_pc1(columns[:, members])
        loadings.append(v)
    matrix = sparse.csc_matrix(
        (np.concatenate(loadings), m.indices.copy(), m.indptr.copy()),
        shape=m.shape,
        dtype=np.float64,
    )
    if dense is None:
        dense = fit_pca(X.iloc[:, rows], int(n_dense))
    elif dense.n_components != int(n_dense) or len(dense.features) != rows.size:
        raise ValueError("The given dense-block PCA does not match the block.")
    return PathwayPC1Transform(
        n_features=int(x.shape[1]),
        loadings=matrix,
        coherence=coherence,
        dense_rows=rows,
        dense=dense,
    )


@dataclass(frozen=True)
class Pc1CoxSettings:
    """Settings of the ``pc1_cox`` arm.

    Attributes:
        alphas: Ridge strengths of the Cox head, in grid order (ties of the
            mean inner C go to the first, as in :func:`best_alpha`).
        n_dense: Principal components of the dense block.
    """

    alphas: tuple[float, ...] = COX_RIDGE_ALPHAS
    n_dense: int = PC1_DENSE_COMPONENTS

    def __post_init__(self) -> None:
        alphas = tuple(float(a) for a in self.alphas)
        object.__setattr__(self, "alphas", alphas)
        if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
            raise ValueError("Ridge strengths must be positive and finite.")
        if len(set(alphas)) != len(alphas):
            raise ValueError("The alpha grid repeats a value.")
        if int(self.n_dense) < 1:
            raise ValueError("n_dense must be at least 1.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity in the store)."""
        return {"alphas": list(self.alphas), "n_dense": int(self.n_dense)}

    @classmethod
    def from_config(
        cls, block: Mapping[str, Any], alphas: Sequence[float]
    ) -> Pc1CoxSettings:
        """Settings from ``baseline.pc1_cox`` and ``baseline.ridge_alphas``."""
        return cls(
            alphas=tuple(float(a) for a in alphas),
            n_dense=int(block.get("n_dense", PC1_DENSE_COMPONENTS)),
        )


@dataclass(frozen=True)
class PathwayPC1CoxFit:
    """PC1 per pathway + Cox ridge of one fold and one mask at its chosen α.

    Attributes:
        transform: Node PC1s and dense PCs of the train fold.
        head: The Cox ridge on their train-standardized scores.
        alpha_index: Position of α in the ridge grid.
    """

    transform: PathwayPC1Transform
    head: CoxRidgeFit
    alpha_index: int

    def linear_predictor(self, X: pd.DataFrame) -> FloatArray:
        """η of the Cox head on the node and dense scores of ``X``."""
        return self.head.linear_predictor(self.transform.scores(X))

    def coefficients(self) -> pd.DataFrame:
        """One row per input: ``kind`` (node/dense), ``index`` (node position
        in the mask's column order, or dense component from 1), ``coef`` (per
        train sd of the score), ``score_sd`` and the node's ``coherence``."""
        k = self.transform.n_nodes
        n_dense = self.head.coef.shape[0] - k
        coherence = np.concatenate([self.transform.coherence, np.full(n_dense, np.nan)])
        return pd.DataFrame(
            {
                "kind": ["node"] * k + ["dense"] * n_dense,
                "index": np.concatenate(
                    [np.arange(k), np.arange(1, n_dense + 1)]
                ).astype(np.int64),
                "coef": self.head.coef,
                "score_sd": self.head.scale,
                "coherence": coherence,
            }
        )

    def summary(self, X_train: pd.DataFrame) -> pd.DataFrame:
        """One row with the fitted state (aggregates only).

        ``lp_var_nodes`` and ``lp_var_dense`` are the train variances of the
        node and dense parts of η (they need not add up to ``train_lp_sd``²:
        node scores are correlated).
        """
        k = self.transform.n_nodes
        z = (self.transform.scores(X_train) - self.head.mean) / self.head.scale
        nodes = z[:, :k] @ self.head.coef[:k]
        dense = z[:, k:] @ self.head.coef[k:]
        coherence = self.transform.coherence
        return pd.DataFrame(
            [
                {
                    "alpha": self.head.alpha,
                    "alpha_index": self.alpha_index,
                    "newton_iter": self.head.n_iter,
                    "n_nodes": k,
                    "n_dense": int(self.head.coef.shape[0] - k),
                    "coherence_q25": float(np.nanquantile(coherence, 0.25)),
                    "coherence_median": float(np.nanmedian(coherence)),
                    "coherence_q75": float(np.nanquantile(coherence, 0.75)),
                    "lp_var_nodes": float(np.var(nodes)),
                    "lp_var_dense": float(np.var(dense)),
                    "train_lp_sd": self.head.train_lp_sd,
                    "train_lp_max_abs": self.head.train_lp_max_abs,
                    **{
                        f"warn_{kind}": self.head.warnings.counts[kind]
                        for kind in WARNING_KINDS
                    },
                }
            ]
        )


class DensePcaCache:
    """The dense block's PCA of each train fold, shared by the masks of a unit.

    Every mask has the same dense block, so its PCA is fitted once per train
    fold of a (repetition, outer fold) and reused by all of them. The cache
    keeps only the current unit: a new (repetition, outer fold) clears it, so
    a serial run never holds more than one unit's folds.
    """

    def __init__(self) -> None:
        self._unit: tuple[Any, ...] | None = None
        self._fits: dict[tuple[Any, ...], PrincipalComponents] = {}

    def get(
        self, fold: FoldData, X: pd.DataFrame, rows: IntArray, n_dense: int
    ) -> PrincipalComponents:
        """The dense PCA of ``fold`` (fitted on first use)."""
        unit = tuple(fold.fold_key[:2])
        if unit != self._unit:
            self._fits.clear()
            self._unit = unit
        key = (fold.fold_key, fold.role, fold.n, int(n_dense))
        fitted = self._fits.get(key)
        if fitted is None:
            fitted = fit_pca(X.iloc[:, rows], int(n_dense))
            self._fits[key] = fitted
        return fitted


class PathwayPC1Cox:
    """PC1 per pathway + Cox ridge, bound to one mask.

    In each outer fold, for this mask:

    1. every inner fold fits each node's PC1 and the dense block's first
       ``n_dense`` PCs on its inner train proteome (the fold pipeline's,
       z-scored on inner train); the 576 + 16 scores are standardized on
       inner train and enter the Cox ridge at every α, scored by the
       validation C-index;
    2. α is chosen by the mean inner C (:func:`score_alpha`,
       :func:`best_alpha`: ties go to the smaller α);
    3. the PCs and the head are refitted on the outer train fold.

    The PCs see only the train proteome; the outcome enters the head and
    the choice of α. Deterministic: no seeds. Each mask is tuned on its own
    (the runner's default tuning group), with the same 12-α budget for the
    expert mask and every control.

    A fold's transform is cached under its identity, so the inner train
    folds fitted in :meth:`tune` are reused when the runner refits them for
    the stored inner predictions.

    Args:
        mask_id: The mask's name (``expert_tau1``, ``perm_sNNNN`` …).
        mask: The boolean mask (proteins × nodes).
        dense_rows: The dense block's protein positions.
        settings: The α grid and the dense components.
        name: Store name of the arm.
        config: The parent arm's configuration (store identity).
        expert: Name of the expert mask (its fits also store coefficients).
        dense_cache: The parent arm's :class:`DensePcaCache` (a new one by
            default).
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        mask_id: str,
        mask: Any,
        dense_rows: npt.ArrayLike,
        settings: Pc1CoxSettings,
        *,
        name: str,
        config: Mapping[str, Any],
        expert: str = EXPERT_MASK,
        dense_cache: DensePcaCache | None = None,
    ) -> None:
        self.mask_id = str(mask_id)
        self.mask = sparse.csc_matrix(mask, dtype=bool)
        self.dense_rows: IntArray = np.sort(
            np.asarray(dense_rows, dtype=np.int64).ravel()
        )
        self.settings = settings
        self.name = name
        self.config: dict[str, Any] = dict(config)
        self.expert = expert
        self._dense_cache = DensePcaCache() if dense_cache is None else dense_cache
        self._transforms: dict[tuple[Any, ...], PathwayPC1Transform] = {}

    def _transform(self, fold: FoldData, where: str) -> PathwayPC1Transform:
        key = (fold.fold_key, fold.role, fold.n)
        cached = self._transforms.get(key)
        if cached is None:
            X = _fold_matrix(fold, where)
            dense = self._dense_cache.get(
                fold, X, self.dense_rows, self.settings.n_dense
            )
            cached = fit_pathway_pc1(
                X, self.mask, self.dense_rows, self.settings.n_dense, dense=dense
            )
            self._transforms[key] = cached
        return cached

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Choose α by the mean inner validation C-index.

        Returns:
            ``alpha`` and ``alpha_index`` (the choice); ``inner_c`` (mean
            inner C of every α, ``None`` where no inner fold could be
            scored); ``n_inner_scored`` (inner folds scored at the chosen α);
            ``n_inner_failed`` (NaN cells of the α × inner-fold grid);
            ``newton_iter_max`` and ``warnings`` (over every inner fit).
        """
        del rng
        _fold_matrix(train, "pc1_cox tune")
        alphas = self.settings.alphas
        log = WarningLog()
        grid = np.full((len(inner_folds), len(alphas)), np.nan)
        newton_max = 0
        for j, fold in enumerate(inner_folds):
            if fold.train.event is None or fold.train.time is None:
                raise RuntimeError("pc1_cox tune: an inner train fold has no outcomes.")
            transform = self._transform(fold.train, "pc1_cox tune")
            s_tr = transform.scores(_fold_matrix(fold.train, "pc1_cox tune"))
            s_val = transform.scores(_fold_matrix(fold.val, "pc1_cox tune"))
            heads = ridge_heads(s_tr, fold.train.event, fold.train.time, alphas)
            for a, head in enumerate(heads):
                if head is None:
                    continue
                log.merge(head.warnings)
                newton_max = max(newton_max, head.n_iter)
                try:
                    grid[j, a] = concordance(fold.val.y, head.linear_predictor(s_val))
                except (NoComparablePairException, ValueError):
                    continue
        scores = [
            score_alpha(alphas[a], grid[:, a].tolist()) for a in range(len(alphas))
        ]
        chosen = best_alpha(scores)
        index = alphas.index(chosen)
        return {
            "alpha": float(chosen),
            "alpha_index": int(index),
            "inner_c": [
                None if np.isnan(s.mean_cindex) else float(s.mean_cindex)
                for s in scores
            ],
            "n_inner_scored": int(np.isfinite(grid[:, index]).sum()),
            "n_inner_failed": int(np.isnan(grid).sum()),
            "newton_iter_max": int(newton_max),
            "warnings": log.as_dict(),
        }

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> PathwayPC1CoxFit:
        """Refit the PCs and the Cox ridge with the chosen α on ``train``."""
        del seed
        index = int(params["alpha_index"])
        alphas = self.settings.alphas
        if not 0 <= index < len(alphas) or alphas[index] != float(params["alpha"]):
            raise ValueError("The chosen alpha is not at alpha_index of the grid.")
        if train.event is None or train.time is None:
            raise RuntimeError("pc1_cox fit: the train fold carries no outcomes.")
        transform = self._transform(train, "pc1_cox fit")
        scores = transform.scores(_fold_matrix(train, "pc1_cox fit"))
        head = fit_cox_ridge(scores, train.event, train.time, alphas[index])
        return PathwayPC1CoxFit(transform=transform, head=head, alpha_index=index)

    def predict_risk(self, model: PathwayPC1CoxFit, test: FoldData) -> FloatArray:
        """Linear predictor of the Cox head (higher = higher hazard)."""
        return model.linear_predictor(_fold_matrix(test, "pc1_cox predict"))

    def predict_survival(
        self, model: PathwayPC1CoxFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x) with Breslow's baseline of the train fold."""
        scores = model.transform.scores(_fold_matrix(test, "pc1_cox predict"))
        return model.head.survival(scores, times)

    def artifacts(
        self, model: PathwayPC1CoxFit, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """The fitted state (``fit``) for every mask; the coefficient of every
        input (``coef``) only for the expert mask (the controls' would add
        ~3 million rows nobody reads)."""
        tables = {"fit": model.summary(_fold_matrix(train, "pc1_cox artifacts"))}
        if self.mask_id == self.expert:
            tables["coef"] = model.coefficients()
        return tables


class PathwayPC1CoxArm:
    """The ``pc1_cox`` arm: :class:`PathwayPC1Cox` for any mask of the folder.

    The runner binds it to each mask with :meth:`for_mask`, which reads the
    mask file and checks its sha256 against ``manifest.csv`` and
    that its empty rows are the dense block (``unassigned_rows.npy``, also
    checked). The arm itself cannot fit without a mask.

    Args:
        masks_dir: ``data/processed/masks``.
        settings: The α grid and the dense components.
        name: Store name of the arm.
        expert: Name of the expert mask.
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        masks_dir: str | Path,
        settings: Pc1CoxSettings | None = None,
        *,
        name: str = "pc1_cox",
        expert: str = EXPERT_MASK,
    ) -> None:
        self.masks_dir = Path(masks_dir)
        self.settings = Pc1CoxSettings() if settings is None else settings
        self.name = name
        self.expert = expert
        self._manifest = read_mask_manifest(self.masks_dir)
        unassigned = read_checked_file(
            self.masks_dir, "unassigned_rows.npy", self._manifest
        )
        self.dense_rows: IntArray = np.sort(np.load(unassigned).astype(np.int64))
        self._dense_cache = DensePcaCache()
        #: Identifies the arm in the store: a store is never merged across
        #: other grids, mask sets, solvers or library versions.
        self.config: dict[str, Any] = {
            "model": "pathway_pc1_cox_ridge",
            "selection": "mean_inner_c",
            "pc1": "node_svd_train_fold",
            "sign_rule": PC1_SIGN_RULE,
            "dense_pca": "train_fold",
            "svd_solver": PCA_SVD_SOLVER,
            "standardize": "train_mean_sd_ddof0",
            "breslow": "stable_reverse_cumsum",
            "cox_solver": COX_RIDGE_SOLVER,
            "expert_mask": expert,
            "masks_manifest_sha256": sha256_file(self.masks_dir / "manifest.csv"),
            "numpy_version": str(np.__version__),
            "sklearn_version": str(sklearn.__version__),
            "sksurv_version": str(sksurv.__version__),
            **self.settings.as_config(),
        }

    def for_mask(self, mask_id: str) -> PathwayPC1Cox:
        """The arm bound to one mask, read from its checked file."""
        path = read_checked_file(self.masks_dir, f"{mask_id}.npz", self._manifest)
        mask = sparse.load_npz(path).tocsc().astype(bool)
        degrees = np.asarray(mask.sum(axis=1)).ravel()
        if not np.array_equal(np.flatnonzero(degrees == 0), self.dense_rows):
            raise ValueError(
                f"{mask_id}: its empty rows are not the dense block "
                "(unassigned_rows.npy)."
            )
        return PathwayPC1Cox(
            mask_id,
            mask,
            self.dense_rows,
            self.settings,
            name=self.name,
            config=self.config,
            expert=self.expert,
            dense_cache=self._dense_cache,
        )

    def _unbound(self) -> RuntimeError:
        return RuntimeError("pc1_cox needs a mask: the runner binds it with for_mask.")

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Not callable: bind a mask first (:meth:`for_mask`)."""
        raise self._unbound()

    def fit(self, train: FoldData, params: Mapping[str, Any], seed: int) -> Any:
        """Not callable: bind a mask first (:meth:`for_mask`)."""
        raise self._unbound()

    def predict_risk(self, model: Any, test: FoldData) -> FloatArray:
        """Not callable: bind a mask first (:meth:`for_mask`)."""
        raise self._unbound()
