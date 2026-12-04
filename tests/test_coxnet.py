"""Tests of the Cox elastic net on the proteome (arm ``coxnet``).

Everything runs on synthetic cohorts with a synthetic log2 proteome (plate
effects, missing cells and a few proteins tied to the hazard), except the last
test, which reads the written fold table and artifacts and skips when they are
absent. Assertion messages give counts and aggregates, never RIDs.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.linear_model.coxph import BreslowEstimator

from tests.test_baselines import _make_cohort, _make_splits
from tests.test_nested_cv import _options, _scrambled, _store
from tfm.data.fold_pipeline import FoldInputs, FoldSpec, fold_matrices
from tfm.data.repeated_splits import make_repeated_splits, serialize_splits
from tfm.data.splits import EXPECTED_COHORT_N
from tfm.evaluation.metrics import concordance
from tfm.models.baselines import (
    COXNET_L1_RATIOS,
    COXNET_N_ALPHAS,
    WARNING_KINDS,
    CoxnetArm,
    CoxnetSettings,
    GridChoice,
    best_grid_point,
    breslow_baseline,
    fit_coxnet_path,
    ratio_key,
)
from tfm.training.nested_cv import (
    Arm,
    CohortData,
    FoldData,
    G0NotPassedError,
    PredictionStore,
    cw_from_fold_table,
    make_cohort_data,
    read_fold_table,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
)

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "04_train_baselines.py"
_PLATES = tuple(f"P{k:02d}" for k in range(5))
#: A short path keeps the synthetic runs fast; the grid of ρ is the design's.
_SETTINGS = CoxnetSettings(n_alphas=12)
_SURV_TIMES: tuple[float, ...] = (365.0, 730.0, 1095.0)
_SPLIT_SEEDS = (42, 43, 44, 45, 46)
_FOLD_TABLE = _ROOT / "reports" / "tables" / "folds" / "coxnet.csv"


# -----------------------------------------------------------------------------
# Synthetic cohort with a proteome.
# -----------------------------------------------------------------------------


def _signal_proteome(
    cohort: pd.DataFrame, n_proteins: int = 150, seed: int = 3
) -> FoldInputs:
    """Log2-like matrix: plate effects, a common axis, NaN cells, and the first
    six proteins tied to the hazard (through the log survival time)."""
    rng = np.random.default_rng(seed)
    n = len(cohort)
    log_t = np.log(cohort["time_to_event_days"].to_numpy(dtype=float))
    signal = -(log_t - log_t.mean()) / log_t.std()
    plate_idx = rng.permutation(np.arange(n) % len(_PLATES))
    loadings = np.zeros(n_proteins)
    loadings[:6] = [0.9, -0.8, 0.7, 0.6, -0.5, 0.5]
    values = (
        rng.normal(10.0, 0.5, size=n_proteins)
        + rng.normal(0.0, 0.4, size=(len(_PLATES), n_proteins))[plate_idx]
        + np.outer(rng.normal(size=n), rng.normal(0.6, 0.2, size=n_proteins))
        + np.outer(signal, loadings)
        + rng.normal(size=(n, n_proteins))
    )
    values[rng.random(values.shape) < 0.02] = np.nan
    rids = cohort["RID"].to_numpy().astype(np.int64)
    index = pd.Index(rids, name="RID")
    X = pd.DataFrame(
        values,
        index=index,
        columns=pd.Index([f"{1000 + k}-1" for k in range(n_proteins)], name="SeqId"),
    )
    batch = pd.Series(np.asarray(_PLATES)[plate_idx], index=index, dtype="string")
    return FoldInputs(X_log2=X, batch=batch, input_sha256="synthetic-coxnet")


def _data(n: int = 150, seed: int = 0) -> tuple[CohortData, pd.DataFrame]:
    covariates, cohort = _make_cohort(n=n, seed=seed)
    time = cohort["time_to_event_days"].to_numpy()
    event = cohort["event"].to_numpy()
    data = make_cohort_data(
        cohort["RID"].to_numpy(),
        time,
        event,
        covariates,
        censor_time=time + 400.0 * event,
        proteome=_signal_proteome(cohort),
    )
    return data, cohort


def _splits(cohort: pd.DataFrame, seeds: tuple[int, ...] = (0, 7)) -> dict[int, Any]:
    return {
        rep: _make_splits(cohort, n_outer=3, n_inner=2, seed=seed)
        for rep, seed in enumerate(seeds, start=1)
    }


def _run(
    tmp: Path,
    data: CohortData,
    splits: dict[int, Any],
    reps: list[int],
    **kwargs: Any,
) -> PredictionStore:
    store = _store(tmp)
    run_nested_cv(
        CoxnetArm(_SETTINGS),
        splits,
        reps,
        data=data,
        store=store,
        options=_options(survival_times=_SURV_TIMES),
        **kwargs,
    )
    return store


# -----------------------------------------------------------------------------
# Settings, grid rule, paths and Breslow.
# -----------------------------------------------------------------------------


def test_coxnet_settings_and_config() -> None:
    """The design's grid by default; the config identifies the arm."""
    default = CoxnetSettings()
    assert default.l1_ratios == COXNET_L1_RATIOS == (0.1, 0.5, 0.9, 1.0)
    assert default.n_alphas == COXNET_N_ALPHAS == 50
    assert default.alpha_min_ratio == "auto"
    block = {
        "l1_ratios": [0.1, 0.5, 0.9, 1.0],
        "n_alphas": 50,
        "alpha_min_ratio": "auto",
        "max_iter": 100000,
        "tol": 1e-7,
    }
    assert CoxnetSettings.from_config(block) == default
    arm = CoxnetArm()
    assert isinstance(arm, Arm)
    assert arm.name == "coxnet" and arm.uses_proteomics
    assert arm.config["l1_ratios"] == [0.1, 0.5, 0.9, 1.0]
    assert arm.config["n_alphas"] == 50 and arm.config["sksurv_version"]
    json.dumps(arm.config)
    assert [ratio_key(r) for r in default.l1_ratios] == ["0.1", "0.5", "0.9", "1.0"]
    for bad in (
        {"l1_ratios": ()},
        {"l1_ratios": (0.0, 0.5)},
        {"l1_ratios": (0.5, 0.5)},
        {"l1_ratios": (1.5,)},
        {"n_alphas": 0},
        {"alpha_min_ratio": "small"},
        {"alpha_min_ratio": 1.0},
        {"max_iter": 0},
        {"tol": 0.0},
    ):
        with pytest.raises(ValueError):
            CoxnetSettings(**bad)


def test_best_grid_point_rule() -> None:
    """Highest mean inner C; ties go to the first ρ, then the larger α; NaN is
    skipped; with nothing scored, the first point (null model)."""
    ratios = (0.1, 0.5)
    nan = float("nan")
    assert best_grid_point(ratios, {0.1: [0.5, 0.6, 0.7], 0.5: [0.5, 0.8, 0.6]}) == (
        GridChoice(0.5, 1)
    )
    tie = {0.1: [0.5, 0.7, 0.7], 0.5: [0.7, 0.6, 0.5]}
    assert best_grid_point(ratios, tie) == GridChoice(0.1, 1)
    assert best_grid_point(ratios, {0.1: [nan, 0.6], 0.5: [nan, nan]}) == (
        GridChoice(0.1, 1)
    )
    assert best_grid_point(ratios, {0.1: [nan, nan], 0.5: [nan]}) == GridChoice(0.1, 0)
    with pytest.raises(ValueError):
        best_grid_point((), {})


def _xy(n: int = 90, p: int = 120, seed: int = 4) -> tuple[np.ndarray, np.ndarray]:
    covariates, cohort = _make_cohort(n=n, seed=seed)
    X = _signal_proteome(cohort, n_proteins=p, seed=seed).X_log2.fillna(10.0)
    x = X.to_numpy(dtype=float)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    y = np.array(
        list(
            zip(
                cohort["event"].astype(bool),
                cohort["time_to_event_days"],
                strict=True,
            )
        ),
        dtype=[("event", "?"), ("time", "<f8")],
    )
    return x, y


def test_coxnet_path_prefix_gives_identical_coefficients() -> None:
    """Fitting the path down to α_k gives exactly the coefficients at α_k of
    the full path (warm starts follow the same sequence): the refit of the arm
    rests on it. The path is the one scikit-survival computes."""
    x, y = _xy()
    for ratio in (0.1, 1.0):
        full = fit_coxnet_path(x, y, ratio, _SETTINGS)
        reference = CoxnetSurvivalAnalysis(l1_ratio=ratio, n_alphas=12).fit(x, y)
        np.testing.assert_array_equal(full.alphas, reference.alphas_)
        np.testing.assert_array_equal(full.coef, reference.coef_)
        assert full.coef.shape == (x.shape[1], 12)
        for k in (0, 5, 11):
            prefix = fit_coxnet_path(
                x, y, ratio, _SETTINGS, alphas=full.alphas[: k + 1]
            )
            np.testing.assert_array_equal(prefix.coef[:, -1], full.coef[:, k])
            # The offset is a dot product of another shape: equal to rounding.
            assert prefix.offset[-1] == pytest.approx(full.offset[k], abs=1e-12)
        risk = full.linear_predictor(x)
        np.testing.assert_allclose(
            risk[:, 7], reference.predict(x, alpha=reference.alphas_[7]), atol=1e-12
        )
        # Index 0 is the null model: every coefficient is zero.
        assert not np.any(full.coef[:, 0])


def test_coxnet_warnings_are_recorded_not_silenced() -> None:
    """A ConvergenceWarning and the all-zero warning are counted by kind."""
    x, y = _xy()
    tight = CoxnetSettings(n_alphas=12, max_iter=1)
    path = fit_coxnet_path(x, y, 0.5, tight)
    assert path.warnings.counts["convergence"] >= 1
    null = fit_coxnet_path(x, y, 0.5, _SETTINGS, alphas=[1e3])
    assert null.warnings.counts["all_zero"] == 1
    assert not np.any(null.coef)
    clean = fit_coxnet_path(x, y, 0.5, _SETTINGS)
    assert clean.warnings.counts == {k: 0 for k in WARNING_KINDS}
    assert set(path.warnings.as_dict()) == {*WARNING_KINDS, "other_messages"}


def test_breslow_baseline_matches_sksurv() -> None:
    """Same times and values as scikit-survival's estimator (with ties)."""
    rng = np.random.default_rng(11)
    n = 200
    eta = rng.normal(0.0, 1.0, size=n)
    time = np.round(rng.exponential(800.0, size=n), -1) + 10.0
    event = rng.random(n) < 0.6
    times, hazard = breslow_baseline(eta, event, time)
    reference = BreslowEstimator().fit(eta, event.astype(np.uint8), time)
    np.testing.assert_array_equal(times, reference.cum_baseline_hazard_.x)
    np.testing.assert_allclose(
        hazard, reference.cum_baseline_hazard_.y, rtol=1e-12, atol=0
    )
    assert np.all(np.diff(hazard) >= 0)


def test_breslow_baseline_stable_where_sksurv_loses_precision() -> None:
    """With a linear predictor as wide as that of an elastic net near its
    smallest α, scikit-survival's running subtraction loses the risk-set sums
    (it warns of an overflow); the reverse cumulative sums match a direct sum."""
    rng = np.random.default_rng(12)
    n = 120
    time = np.arange(1.0, n + 1.0) * 10.0
    event = np.ones(n, dtype=bool)
    # Early patients have a huge risk: once they leave, the remaining
    # risk-set sums are tiny compared with the running total.
    eta = np.where(np.arange(n) < 20, 42.0, rng.normal(-2.0, 1.0, size=n))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        reference = BreslowEstimator().fit(eta, event.astype(np.uint8), time)
    y_sksurv = reference.cum_baseline_hazard_.y
    times, hazard = breslow_baseline(eta, event, time)
    direct = []
    total = 0.0
    for t in times:
        at_risk = math.fsum(
            math.exp(e) for e, tt in zip(eta, time, strict=True) if tt >= t
        )
        total += 1.0 / at_risk
        direct.append(total)
    np.testing.assert_allclose(hazard, direct, rtol=1e-10)
    assert np.all(np.isfinite(hazard)) and np.all(np.diff(hazard) >= 0)
    # scikit-survival's last values are wrong by many orders of magnitude.
    assert not np.allclose(y_sksurv[-5:], direct[-5:], rtol=1e-3)
    with pytest.raises(ValueError):
        breslow_baseline(eta, np.zeros(n, dtype=bool), time)


# -----------------------------------------------------------------------------
# The arm through the runner.
# -----------------------------------------------------------------------------


def test_coxnet_arm_runs(tmp_path: Path) -> None:
    """Predictions, survival, inner predictions, artifacts and params of every
    fold; the proteomic signal is found."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(tmp_path, data, splits, [1, 2])

    predictions = read_predictions(store, "coxnet")
    assert len(predictions) == 2 * data.n
    surv = predictions[[f"surv_{int(t)}" for t in _SURV_TIMES]].to_numpy()
    assert np.all((surv >= 0) & (surv <= 1))
    assert np.all(np.diff(surv, axis=1) <= 0)
    inner = read_inner_predictions(store, "coxnet")
    assert len(inner) == sum(len(f["train_rids"]) for r in splits for f in splits[r])

    table = read_fold_table(store, "coxnet")
    assert len(table) == 6
    fits = pd.read_parquet(store.artifact_path("coxnet", "fit"))
    coef = pd.read_parquet(store.artifact_path("coxnet", "coef"))
    assert len(fits) == 6
    for row, (_, fit) in zip(table.itertuples(), fits.iterrows(), strict=True):
        params = json.loads(row.params)
        key = ratio_key(params["l1_ratio"])
        assert params["l1_ratio"] in _SETTINGS.l1_ratios
        assert set(params["alphas"]) == {ratio_key(r) for r in _SETTINGS.l1_ratios}
        assert len(params["inner_c"][key]) == len(params["alphas"][key]) == 12
        assert params["alphas"][key][params["alpha_index"]] == params["alpha"]
        assert fit["alpha"] == params["alpha"]
        assert fit["alpha_index"] == params["alpha_index"]
        chosen = params["inner_c"][key][params["alpha_index"]]
        finite = [
            c for grid in params["inner_c"].values() for c in grid if c is not None
        ]
        assert chosen == max(finite)
        fold_coef = coef[
            (coef["rep"] == row.rep) & (coef["outer_fold"] == row.outer_fold)
        ]
        assert len(fold_coef) == int(fit["n_nonzero"])
        assert set(params["warnings"]) == {"path", "inner"}
    assert set(coef.columns) == {
        "rep",
        "outer_fold",
        "mask_id",
        "seed",
        "protein",
        "coef",
    }
    # The largest mean |coefficient| (0 where not selected) is on the six
    # signal proteins, and the arm ranks the test patients.
    weight = coef.assign(size=coef["coef"].abs()).groupby("protein")["size"].sum()
    top = weight.sort_values(ascending=False).index[:3]
    assert set(top) <= {f"{1000 + k}-1" for k in range(6)}
    assert cw_from_fold_table(table) > 0.65


def test_coxnet_no_leakage(tmp_path: Path) -> None:
    """The test fold reaches nothing fitted: changing its proteome or its
    labels leaves the params, the coefficients and the inner predictions
    unchanged; only a changed proteome moves the test predictions."""
    data, cohort = _data()
    splits = _splits(cohort)
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for label in ("base", "proteome", "labels"):
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        store = _run(tmp_path / label, variant, splits, [1], outer_folds=[0])
        runs[label] = {
            "pred": read_predictions(store, "coxnet"),
            "inner": read_inner_predictions(store, "coxnet"),
            "table": read_fold_table(store, "coxnet"),
            "coef": pd.read_parquet(store.artifact_path("coxnet", "coef")),
            "fit": pd.read_parquet(store.artifact_path("coxnet", "fit")),
        }
    base = runs["base"]
    for label in ("proteome", "labels"):
        changed = runs[label]
        assert changed["table"]["params"].tolist() == base["table"]["params"].tolist()
        assert_frame_equal(changed["inner"], base["inner"])
        assert_frame_equal(changed["coef"], base["coef"])
        assert_frame_equal(changed["fit"], base["fit"])
    assert_frame_equal(runs["labels"]["pred"], base["pred"])
    assert not np.allclose(runs["proteome"]["pred"]["risk"], base["pred"]["risk"])


def test_coxnet_uses_fold_pipeline(tmp_path: Path) -> None:
    """The arm's choice and predictions are those of scikit-survival fitted by
    hand on the fold pipeline's matrices: outer path on the outer train
    matrix, inner scores on matrices preprocessed on each inner train, refit on
    the outer train; and its survival equals scikit-survival's own Breslow."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(tmp_path, data, splits, [1], outer_folds=[0])
    params = json.loads(read_fold_table(store, "coxnet")["params"].iloc[0])
    stored = read_predictions(store, "coxnet").set_index("RID")
    stored_inner = read_inner_predictions(store, "coxnet")

    assert data.proteome is not None
    fold = splits[1][0]
    train = tuple(int(r) for r in fold["train_rids"])
    test = tuple(int(r) for r in fold["test_rids"])
    outer = fold_matrices(data.proteome, FoldSpec(1, 0, None, train, test))
    labels = data.labels

    def target(rids: tuple[int, ...]) -> np.ndarray:
        frame = labels.loc[list(rids)]
        return np.array(
            list(zip(frame["event"], frame["time"], strict=True)),
            dtype=[("event", "?"), ("time", "<f8")],
        )

    x_outer = outer.X_train.to_numpy(np.float64)
    paths = {
        r: CoxnetSurvivalAnalysis(l1_ratio=r, n_alphas=12).fit(x_outer, target(train))
        for r in _SETTINGS.l1_ratios
    }
    fold_scores: dict[float, list[list[float]]] = {r: [] for r in _SETTINGS.l1_ratios}
    inner_models = []
    for j, inner in enumerate(fold["inner_folds"]):
        itrain = tuple(int(r) for r in inner["train_rids"])
        ival = tuple(int(r) for r in inner["val_rids"])
        m = fold_matrices(data.proteome, FoldSpec(1, 0, j, itrain, ival))
        inner_models.append((m, itrain, ival))
        for r in _SETTINGS.l1_ratios:
            model = CoxnetSurvivalAnalysis(l1_ratio=r, alphas=paths[r].alphas_).fit(
                m.X_train.to_numpy(np.float64), target(itrain)
            )
            x_val = m.X_test.to_numpy(np.float64)
            fold_scores[r].append(
                [
                    concordance(target(ival), model.predict(x_val, alpha=a))
                    for a in model.alphas_
                ]
            )
    grid = {r: np.mean(np.array(v), axis=0).tolist() for r, v in fold_scores.items()}
    for r in _SETTINGS.l1_ratios:
        assert params["alphas"][ratio_key(r)] == [float(a) for a in paths[r].alphas_]
        np.testing.assert_allclose(params["inner_c"][ratio_key(r)], grid[r], atol=1e-12)
    choice = best_grid_point(_SETTINGS.l1_ratios, grid)
    assert (params["l1_ratio"], params["alpha_index"]) == tuple(choice)

    alpha = params["alpha"]
    final = CoxnetSurvivalAnalysis(
        l1_ratio=choice.l1_ratio,
        alphas=paths[choice.l1_ratio].alphas_[: choice.alpha_index + 1],
        fit_baseline_model=True,
    ).fit(x_outer, target(train))
    x_test = outer.X_test.to_numpy(np.float64)
    expected = final.predict(x_test, alpha=alpha)
    np.testing.assert_allclose(
        stored.loc[list(test), "risk"].to_numpy(), expected, atol=1e-10
    )
    sksurv_surv = final.predict_survival_function(x_test, alpha=alpha)
    for t in _SURV_TIMES:
        values = np.array([float(np.atleast_1d(fn(t))[0]) for fn in sksurv_surv])
        np.testing.assert_allclose(
            stored.loc[list(test), f"surv_{int(t)}"].to_numpy(), values, atol=1e-10
        )
    # Inner predictions: the inner model at the chosen point, inner matrices.
    for j, (m, itrain, ival) in enumerate(inner_models):
        model = CoxnetSurvivalAnalysis(
            l1_ratio=choice.l1_ratio,
            alphas=paths[choice.l1_ratio].alphas_[: choice.alpha_index + 1],
        ).fit(m.X_train.to_numpy(np.float64), target(itrain))
        rows = stored_inner[stored_inner["inner_fold"] == j].set_index("RID")
        np.testing.assert_allclose(
            rows.loc[list(ival), "risk"].to_numpy(),
            model.predict(m.X_test.to_numpy(np.float64), alpha=alpha),
            atol=1e-10,
        )
    # The raw log2 matrix would give other predictions: the pipeline matters.
    raw = data.proteome.X_log2.loc[list(test)].fillna(10.0).to_numpy()
    assert not np.allclose(final.predict(raw, alpha=alpha), expected)


def test_coxnet_rejects_bad_inputs(tmp_path: Path) -> None:
    """No proteome, a chosen α that is not in its path, or other columns."""
    data, cohort = _data(n=90)
    splits = _splits(cohort, seeds=(0,))
    arm = CoxnetArm(_SETTINGS)
    rids = tuple(int(r) for r in splits[1][0]["train_rids"])
    assert data.proteome is not None
    m = fold_matrices(
        data.proteome,
        FoldSpec(1, 0, None, rids, tuple(int(r) for r in splits[1][0]["test_rids"])),
    )
    labels = data.labels.loc[list(rids)]
    train = FoldData(
        1,
        0,
        None,
        "train",
        rids,
        data.clinical.loc[list(rids)],
        m.X_train,
        labels["time"].to_numpy(),
        labels["event"].to_numpy(),
    )
    no_proteome = FoldData(1, 0, None, "train", rids, data.clinical.loc[list(rids)])
    with pytest.raises(ValueError, match="no proteome"):
        arm.tune(no_proteome, (), np.random.default_rng(0))
    path = fit_coxnet_path(m.X_train.to_numpy(), train.y, 0.5, _SETTINGS)
    params = {
        "l1_ratio": 0.5,
        "alpha_index": 3,
        "alpha": float(path.alphas[3]),
        "alphas": {"0.5": [float(a) for a in path.alphas]},
    }
    model = arm.fit(train, params, -1)
    assert model.alpha == params["alpha"] and model.alpha_index == 3
    with pytest.raises(ValueError, match="alpha_index"):
        arm.fit(train, {**params, "alpha": float(path.alphas[4])}, -1)
    reordered = FoldData(
        1, 0, None, "eval", rids, train.clinical, m.X_train.iloc[:, ::-1]
    )
    with pytest.raises(ValueError, match="columns differ"):
        arm.predict_risk(model, reordered)


# -----------------------------------------------------------------------------
# The script on a synthetic project.
# -----------------------------------------------------------------------------


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("train_baselines_coxnet", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _synthetic_project(
    root: Path, gate_open: bool
) -> tuple[DictConfig, Path, pd.Series]:
    """Files of a 339-patient project with a proteome, its config and a
    versioned base config holding the gate; returns the RIDs too."""
    n = EXPECTED_COHORT_N
    covariates, cohort = _make_cohort(n=n, seed=21)
    rng = np.random.default_rng(8)
    rids = np.sort(rng.choice(np.arange(700_000, 800_000), size=n, replace=False))
    covariates["RID"] = rids
    cohort["RID"] = rids
    time = cohort["time_to_event_days"].to_numpy()
    event = cohort["event"].to_numpy().astype(bool)
    interim = root / "data" / "interim"
    processed = root / "data" / "processed"
    for directory in (interim, processed):
        directory.mkdir(parents=True)
    covariates.to_parquet(interim / "covariates_baseline.parquet")
    cohort.to_parquet(interim / "cohort.parquet")
    pd.DataFrame(
        {
            "RID": rids,
            "c_last_visit_days": time + 100.0 * event,
            "c_phase_end_days": time + 500.0 * event,
            "c_data_end_days": time + 900.0 * event,
        }
    ).to_parquet(interim / "converter_followup.parquet")
    pd.DataFrame(
        {
            "RID": rids,
            "measure": "cdrsb",
            "window_years": 4.0,
            "slope": rng.normal(0.3, 0.5, size=n),
            "valid": True,
            "in_main_cohort": True,
        }
    ).to_parquet(interim / "decline_slopes.parquet")
    proteome = _signal_proteome(cohort, n_proteins=80, seed=5)
    proteome.X_log2.to_parquet(interim / "somascan_log2.parquet")
    proteome.batch.rename("plate_id").to_frame().to_parquet(
        interim / "batch_metadata.parquet"
    )
    pd.DataFrame(
        {"EntrezGeneSymbol": [f"GENE{k}" for k in range(80)]},
        index=pd.Index(proteome.X_log2.columns, name="SeqId"),
    ).to_parquet(interim / "aptamer_meta.parquet")
    strat = pd.DataFrame(
        {
            "event": event.astype(int),
            "APOE4_carrier": (covariates["apoe4"].to_numpy() > 0).astype(int),
        },
        index=pd.Index(rids.astype(np.int64), name="RID"),
    )
    for rep, folds in make_repeated_splits(
        strat, _SPLIT_SEEDS, n_outer=5, n_inner=3
    ).items():
        file_name = "cv_splits.pkl" if rep == 1 else f"cv_splits_rep{rep}.pkl"
        (processed / file_name).write_bytes(serialize_splits(folds))

    base_yaml = root / "base.yaml"
    base_yaml.write_text(
        f"preregistration:\n  g0_passed: {'true' if gate_open else 'false'}\n",
        encoding="utf-8",
    )
    reports = root / "reports"
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "splits": {
                "n_outer": 5,
                "n_inner": 3,
                "strat": "event_x_apoe4_carrier",
                "repeated": {"seeds": list(_SPLIT_SEEDS), "sha256": None},
            },
            "preregistration": {"g0_passed": gate_open},
            "nested_cv": {
                "n_jobs": 1,
                "threads_per_worker": 1,
                "converter_censoring": "data_end",
                "uno_tau_days": 1461,
                "auc_days": {"auc_24": 730, "auc_36": 1095},
                "survival_times_days": [365, 730, 1095, 1461],
                "store_inner_predictions": True,
                "use_fold_cache": True,
            },
            "data": {
                "outputs": {
                    "cohort_parquet": str(interim / "cohort.parquet"),
                    "covariates_parquet": str(interim / "covariates_baseline.parquet"),
                    "converter_followup_parquet": str(
                        interim / "converter_followup.parquet"
                    ),
                    "decline_slopes_parquet": str(interim / "decline_slopes.parquet"),
                    "somascan_log2_parquet": str(interim / "somascan_log2.parquet"),
                    "batch_metadata_parquet": str(interim / "batch_metadata.parquet"),
                    "aptamer_meta_parquet": str(interim / "aptamer_meta.parquet"),
                    "cv_splits_pkl": str(processed / "cv_splits.pkl"),
                    "cv_splits_rep_pkl": str(processed / "cv_splits_rep{rep}.pkl"),
                    "fold_cache_dir": str(interim / "folds"),
                    "predictions_dir": str(processed / "predictions"),
                    "fold_tables_dir": str(reports / "tables" / "folds"),
                    "nested_cv_checkpoint_dir": str(interim / "checkpoints"),
                }
            },
            "baseline": {
                "model": "coxnet",
                "reps": [1],
                "store_mode": "merge",
                "coxnet": {
                    "l1_ratios": [0.1, 0.5, 0.9, 1.0],
                    "n_alphas": 10,
                    "alpha_min_ratio": "auto",
                    "max_iter": 100000,
                    "tol": 1e-7,
                },
                "outputs": {"arm_log": str(reports / "logs" / "baseline_{arm}.txt")},
            },
        }
    )
    return cfg, base_yaml, cohort["RID"]


def test_train_baselines_script_coxnet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script refuses to run before G0 (writing nothing), then runs the arm
    and logs the non-zero coefficients and the warnings of every fold, with
    aggregates only."""
    script = _load_script(monkeypatch)
    closed_cfg, closed_base, _ = _synthetic_project(tmp_path / "closed", False)
    with pytest.raises(G0NotPassedError):
        script.run_coxnet_arm(closed_cfg, base_yaml=closed_base)
    assert not (tmp_path / "closed" / "data" / "processed" / "predictions").exists()
    assert not (tmp_path / "closed" / "reports").exists()

    cfg, base_yaml, rids = _synthetic_project(tmp_path / "open", True)
    summary = script.run_coxnet_arm(cfg, base_yaml=base_yaml)
    assert summary.n_units == 5
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    table = read_fold_table(store, "coxnet")
    assert len(table) == 5 and table["c_harrell"].notna().all()
    log_path = Path(str(cfg.baseline.outputs.arm_log).format(arm="coxnet"))
    log = log_path.read_text(encoding="utf-8")
    assert "Non-zero coefficients per fold: median" in log
    assert "Warnings raised by scikit-survival" in log
    assert "GENE0" in log  # gene symbols of the most often selected proteins
    assert log.count("\n   1    ") >= 5  # one line per fold of repetition 1
    assert "G0 passed" in log
    # The fold cache was filled (outer and inner folds) and reused on a rerun.
    cache = Path(cfg.data.outputs.fold_cache_dir)
    n_cached = len(list(cache.rglob("*.parquet")))
    assert n_cached > 0
    script.run_coxnet_arm(cfg, base_yaml=base_yaml)
    assert len(list(cache.rglob("*.parquet"))) == n_cached
    assert read_fold_table(store, "coxnet").equals(table)

    tokens_rids = {str(int(r)) for r in rids}
    for path in (log_path, store.fold_table_path("coxnet")):
        text = path.read_text(encoding="utf-8")
        assert not text.count("\r"), path.name
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not tokens_rids & tokens, f"{path.name} contains patient identifiers"


# -----------------------------------------------------------------------------
# Real run (skipped without the written outputs; aggregates only).
# -----------------------------------------------------------------------------


def test_real_coxnet_outputs() -> None:
    """The written fold table: the 25 folds, every metric
    estimable, and a valid (ρ, α) per fold; with the artifacts, the non-zero
    coefficients of every fold."""
    if not _FOLD_TABLE.exists():
        pytest.skip("coxnet fold table not present.")
    store = PredictionStore(
        _ROOT / "data" / "processed" / "predictions", _FOLD_TABLE.parent
    )
    table = read_fold_table(store, "coxnet")
    assert len(table) == 25
    assert sorted(table["rep"].unique()) == [1, 2, 3, 4, 5]
    assert set(table["n_test"]) == {67, 68}
    assert (table.groupby("rep")["n_test"].sum() == 339).all()
    assert (table.groupby("rep")["n_events"].sum() == 170).all()
    assert table[["c_harrell", "uno_c", "auc_24", "auc_36"]].notna().all().all()
    for raw in table["params"]:
        params = json.loads(raw)
        key = ratio_key(params["l1_ratio"])
        assert params["l1_ratio"] in COXNET_L1_RATIOS
        assert len(params["alphas"][key]) == COXNET_N_ALPHAS
        assert params["alphas"][key][params["alpha_index"]] == params["alpha"]
    fit_path = store.artifact_path("coxnet", "fit")
    if not fit_path.exists():
        return
    fits = pd.read_parquet(fit_path)
    assert len(fits) == 25 and (fits["n_nonzero"] >= 0).all()
    coef_path = store.artifact_path("coxnet", "coef")
    if coef_path.exists():
        coef = pd.read_parquet(coef_path)
        counts = coef.groupby(["rep", "outer_fold"]).size()
        merged = fits.set_index(["rep", "outer_fold"])["n_nonzero"]
        assert (counts.reindex(merged.index, fill_value=0) == merged).all()
