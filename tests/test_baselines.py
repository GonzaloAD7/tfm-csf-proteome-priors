"""Clinical baseline tests (synthetic; no external data).

Covers the model contract (``ClinicalCoxBaseline``), inner-CV ridge selection
(``select_ridge_alpha``), and the nested-CV orchestrator
(``run_clinical_baseline_cv``), including the anti-leakage guarantee that the
standardizer is fit on the train fold only and the nested-CV coverage that
every subject is scored out-of-fold exactly once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from tfm.evaluation.metrics import make_structured_target
from tfm.models.baselines import (
    CLINICAL_CONTINUOUS,
    ClinicalCoxBaseline,
    run_clinical_baseline_cv,
    select_ridge_alpha,
)


def _make_cohort(
    n: int = 150, seed: int = 0, signal: float = 1.5, base_years: float = 4.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic covariates + cohort with survival times driven by covariates."""
    rng = np.random.default_rng(seed)
    age = rng.normal(72, 7, n).clip(55, 92)
    education = rng.integers(8, 20, n)
    mmse = rng.normal(27, 2, n).clip(18, 30)
    cdrsb = rng.normal(2.5, 1.3, n).clip(0, 12)
    adas13 = rng.normal(16, 6, n).clip(2, 50)
    faq = rng.normal(6, 5, n).clip(0, 30)
    ravlt = rng.normal(34, 10, n).clip(5, 70)
    sex = rng.choice(["M", "F"], n)
    apoe4 = rng.integers(0, 3, n)

    def z(a: np.ndarray) -> np.ndarray:
        return (a - a.mean()) / a.std()

    lp = signal * (0.8 * z(cdrsb) + 0.6 * z(adas13) - 0.5 * z(mmse) + 0.3 * (apoe4 - 1))
    t_years = rng.exponential(scale=base_years / np.exp(lp - lp.mean()))
    c_years = rng.uniform(1.5, 8.0, size=n)
    event = (t_years <= c_years).astype(int)
    time_days = np.minimum(t_years, c_years) * 365.0

    rids = np.arange(1, n + 1)
    covariates = pd.DataFrame(
        {
            "RID": rids,
            "age": age,
            "sex": pd.Categorical(sex, categories=["M", "F"]),
            "education": pd.array(education, dtype="Int64"),
            "apoe4": apoe4,
            "mmse": mmse,
            "cdrsb": cdrsb,
            "adas13": adas13,
            "faq": faq,
            "ravlt_immediate": ravlt,
        }
    )
    cohort = pd.DataFrame(
        {"RID": rids, "event": event, "time_to_event_days": time_days}
    )
    return covariates, cohort


def _make_splits(
    cohort: pd.DataFrame, n_outer: int = 3, n_inner: int = 2, seed: int = 0
) -> list[dict[str, Any]]:
    """Build a nested-CV structure like the split files over the toy cohort."""
    rids = cohort["RID"].to_numpy()
    events = cohort["event"].to_numpy()
    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    splits: list[dict[str, Any]] = []
    for k, (tr, te) in enumerate(outer.split(rids, events)):
        tr_rids, te_rids = rids[tr], rids[te]
        inner = StratifiedKFold(
            n_splits=n_inner, shuffle=True, random_state=seed + k + 1
        )
        inner_folds: list[dict[str, Any]] = []
        for itr, ival in inner.split(tr_rids, events[tr]):
            inner_folds.append(
                {
                    "train_rids": [int(x) for x in tr_rids[itr]],
                    "val_rids": [int(x) for x in tr_rids[ival]],
                }
            )
        splits.append(
            {
                "outer_fold": k,
                "train_rids": [int(x) for x in tr_rids],
                "val_rids": [],
                "test_rids": [int(x) for x in te_rids],
                "inner_folds": inner_folds,
            }
        )
    return splits


# ---------------------------------------------------------------------------
# Model contract
# ---------------------------------------------------------------------------


def test_predict_before_fit_raises() -> None:
    model = ClinicalCoxBaseline(alpha=1.0)
    with pytest.raises(RuntimeError, match="before fit"):
        model.predict_risk(pd.DataFrame())


def test_missing_covariate_raises() -> None:
    covariates, cohort = _make_cohort(n=60, seed=0)
    covariates = covariates.drop(columns=["mmse"])
    covi = covariates.set_index("RID")
    cohi = cohort.set_index("RID").loc[covi.index]
    y = make_structured_target(
        cohi["event"].to_numpy(), cohi["time_to_event_days"].to_numpy()
    )
    with pytest.raises(ValueError, match="mmse"):
        ClinicalCoxBaseline(alpha=1.0).fit(covi, y)


def test_predict_risk_shape_and_finite() -> None:
    covariates, cohort = _make_cohort(n=120, seed=1)
    covi = covariates.set_index("RID")
    cohi = cohort.set_index("RID").loc[covi.index]
    y = make_structured_target(
        cohi["event"].to_numpy(), cohi["time_to_event_days"].to_numpy()
    )
    model = ClinicalCoxBaseline(alpha=1.0).fit(covi.iloc[:90], y[:90])
    risk = model.predict_risk(covi.iloc[90:])
    assert risk.shape == (30,)
    assert np.isfinite(risk).all()


# ---------------------------------------------------------------------------
# Anti-leakage: standardizer fit on train only
# ---------------------------------------------------------------------------


def test_scaler_fit_on_train_only() -> None:
    covariates, cohort = _make_cohort(n=80, seed=3)
    covi = covariates.set_index("RID")
    cohi = cohort.set_index("RID").loc[covi.index]
    y = make_structured_target(
        cohi["event"].to_numpy(), cohi["time_to_event_days"].to_numpy()
    )
    X_tr, X_te = covi.iloc[:60].copy(), covi.iloc[60:].copy()
    # Shift the test age distribution hard; if it leaked into the scaler the
    # fitted mean would move.
    X_te["age"] = X_te["age"] + 100.0

    model = ClinicalCoxBaseline(alpha=1.0).fit(X_tr, y[:60])
    scaler = model._pipeline.named_steps["pre"].transformers_[0][1].named_steps["scale"]

    age_idx = list(CLINICAL_CONTINUOUS).index("age")
    train_age_mean = float(pd.to_numeric(X_tr["age"]).astype(float).mean())
    pooled_age_mean = float(pd.concat([X_tr["age"], X_te["age"]]).astype(float).mean())
    assert scaler.mean_[age_idx] == pytest.approx(train_age_mean, rel=1e-9)
    assert abs(scaler.mean_[age_idx] - pooled_age_mean) > 1.0


# ---------------------------------------------------------------------------
# Inner-CV ridge selection
# ---------------------------------------------------------------------------


def test_select_ridge_alpha_picks_from_grid() -> None:
    covariates, cohort = _make_cohort(n=120, seed=4)
    covi = covariates.set_index("RID")
    cohi = cohort.set_index("RID").loc[covi.index]
    y = make_structured_target(
        cohi["event"].to_numpy(), cohi["time_to_event_days"].to_numpy()
    )
    splits = _make_splits(cohort, n_outer=3, n_inner=2, seed=4)
    inner = splits[0]["inner_folds"]
    train_rids = splits[0]["train_rids"]
    X_tr = covi.loc[train_rids]
    pos = covi.index.get_indexer(train_rids)
    y_tr = y[pos]

    alphas = [0.1, 1.0, 10.0]
    selection = select_ridge_alpha(X_tr, y_tr, inner, alphas)
    assert selection.best_alpha in alphas
    assert len(selection.scores) == len(alphas)
    assert all(s.alpha in alphas for s in selection.scores)


# ---------------------------------------------------------------------------
# Nested-CV orchestrator
# ---------------------------------------------------------------------------


def test_clinical_baseline_runs() -> None:
    covariates, cohort = _make_cohort(n=150, seed=5)
    splits = _make_splits(cohort, n_outer=3, n_inner=2, seed=5)
    result = run_clinical_baseline_cv(
        covariates, cohort, splits, alphas=[0.1, 1.0, 10.0], n_boot=200, boot_seed=0
    )
    table = result.table
    expected_cols = [
        "fold",
        "n_train",
        "n_test",
        "n_events_test",
        "best_alpha",
        "c_index",
        "c_index_ci_low",
        "c_index_ci_high",
        "td_auc_24m",
        "td_auc_36m",
        "td_auc_48m",
    ]
    assert list(table.columns) == expected_cols
    # 3 per-fold rows + 1 aggregate.
    assert len(table) == 4
    assert (table["fold"] == "aggregate").sum() == 1

    per_fold = table[table["fold"] != "aggregate"]
    assert per_fold["c_index"].between(0.0, 1.0).all()
    assert per_fold["c_index"].notna().all()
    assert per_fold["best_alpha"].isin([0.1, 1.0, 10.0]).all()

    agg = table[table["fold"] == "aggregate"].iloc[0]
    assert (
        0.0 <= agg["c_index_ci_low"] <= agg["c_index"] <= agg["c_index_ci_high"] <= 1.0
    )


def test_clinical_baseline_beats_random() -> None:
    covariates, cohort = _make_cohort(n=200, seed=6, signal=2.0)
    splits = _make_splits(cohort, n_outer=5, n_inner=3, seed=6)
    result = run_clinical_baseline_cv(
        covariates, cohort, splits, alphas=[0.01, 0.1, 1.0, 10.0], n_boot=200
    )
    agg = result.table[result.table["fold"] == "aggregate"].iloc[0]
    assert agg["c_index"] > 0.6


def test_clinical_baseline_oof_covers_each_subject_once() -> None:
    covariates, cohort = _make_cohort(n=150, seed=7)
    splits = _make_splits(cohort, n_outer=3, n_inner=2, seed=7)
    result = run_clinical_baseline_cv(
        covariates, cohort, splits, alphas=[0.1, 1.0], n_boot=50
    )
    oof_rids = result.oof["RID"].tolist()
    assert sorted(oof_rids) == sorted(cohort["RID"].tolist())
    assert len(oof_rids) == len(set(oof_rids))  # each exactly once


def test_clinical_baseline_reproducible() -> None:
    covariates, cohort = _make_cohort(n=150, seed=8)
    splits = _make_splits(cohort, n_outer=3, n_inner=2, seed=8)
    kwargs: dict[str, Any] = dict(alphas=[0.1, 1.0, 10.0], n_boot=200, boot_seed=3)
    a = run_clinical_baseline_cv(covariates, cohort, splits, **kwargs)
    b = run_clinical_baseline_cv(covariates, cohort, splits, **kwargs)
    pd.testing.assert_frame_equal(a.table, b.table)
    pd.testing.assert_frame_equal(a.oof, b.oof)
