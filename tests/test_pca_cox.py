"""Tests of PCA + Cox ridge on the proteome (arm ``pca_cox``).

Everything runs on synthetic cohorts with a synthetic log2 proteome (the one
of ``tests/test_coxnet.py``: plate effects, a common axis, missing cells and a
few proteins tied to the hazard), except the last test, which reads the
written fold table and artifacts and skips when they are absent. Assertion
messages give counts and aggregates, never RIDs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis

from tests.test_coxnet import _data, _load_script, _splits, _synthetic_project
from tests.test_nested_cv import _options, _scrambled, _store
from tfm.data.fold_pipeline import FoldSpec, fold_matrices
from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.dominant_axis import principal_axes
from tfm.evaluation.metrics import concordance, make_structured_target
from tfm.models.baselines import (
    COX_RIDGE_ALPHAS,
    PCA_COMPONENTS,
    PCA_SVD_SOLVER,
    WARNING_KINDS,
    PcaCoxArm,
    PcaCoxSettings,
    best_grid_point,
    fit_cox_ridge,
    fit_pca,
    standardize_on_train,
)
from tfm.training.nested_cv import (
    Arm,
    CohortData,
    FoldData,
    G0NotPassedError,
    InnerFold,
    PredictionStore,
    cw_from_fold_table,
    load_cohort_data,
    read_fold_table,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
)

_ROOT = Path(__file__).resolve().parents[1]
#: A small grid keeps the synthetic runs fast (inner train folds of ~50).
_SETTINGS = PcaCoxSettings(n_components=(2, 4, 8), alphas=(0.1, 1.0, 10.0, 100.0))
_SURV_TIMES: tuple[float, ...] = (365.0, 730.0, 1095.0)
_FOLD_TABLE = _ROOT / "reports" / "tables" / "folds" / "pca_cox.csv"


def _run(
    tmp: Path,
    data: CohortData,
    splits: dict[int, Any],
    reps: list[int],
    **kwargs: Any,
) -> PredictionStore:
    store = _store(tmp)
    run_nested_cv(
        PcaCoxArm(_SETTINGS),
        splits,
        reps,
        data=data,
        store=store,
        options=_options(survival_times=_SURV_TIMES),
        **kwargs,
    )
    return store


def _target(labels: pd.DataFrame, rids: tuple[int, ...]) -> np.ndarray:
    frame = labels.loc[list(rids)]
    return make_structured_target(frame["event"].to_numpy(), frame["time"].to_numpy())


def _train_fold(data: CohortData, splits: dict[int, Any]) -> tuple[FoldData, Any]:
    """The outer train fold 0 of repetition 1, with its fold matrices."""
    assert data.proteome is not None
    fold = splits[1][0]
    train = tuple(int(r) for r in fold["train_rids"])
    test = tuple(int(r) for r in fold["test_rids"])
    m = fold_matrices(data.proteome, FoldSpec(1, 0, None, train, test))
    labels = data.labels.loc[list(train)]
    fold_data = FoldData(
        1,
        0,
        None,
        "train",
        train,
        data.clinical.loc[list(train)],
        m.X_train,
        labels["time"].to_numpy(),
        labels["event"].to_numpy(),
    )
    return fold_data, m


# -----------------------------------------------------------------------------
# Settings, PCA and the Cox ridge head.
# -----------------------------------------------------------------------------


def test_pca_cox_settings_and_config() -> None:
    """The design's grid by default; the config identifies the arm."""
    default = PcaCoxSettings()
    assert default.n_components == PCA_COMPONENTS == (8, 16, 32, 64)
    assert default.alphas == COX_RIDGE_ALPHAS
    assert len(default.alphas) == 12
    assert default.alphas[0] == 0.01 and default.alphas[-1] == 3000.0
    block = {"n_components": [8, 16, 32, 64]}
    assert PcaCoxSettings.from_config(block, list(COX_RIDGE_ALPHAS)) == default
    arm = PcaCoxArm()
    assert isinstance(arm, Arm)
    assert arm.name == "pca_cox" and arm.uses_proteomics
    assert arm.config["n_components"] == [8, 16, 32, 64]
    assert arm.config["alphas"] == list(COX_RIDGE_ALPHAS)
    assert arm.config["svd_solver"] == PCA_SVD_SOLVER == "full"
    assert arm.config["sklearn_version"] and arm.config["sksurv_version"]
    json.dumps(arm.config)
    for bad in (
        {"n_components": ()},
        {"n_components": (0, 8)},
        {"n_components": (16, 8)},
        {"n_components": (8, 8)},
        {"alphas": ()},
        {"alphas": (0.0, 1.0)},
        {"alphas": (1.0, 1.0)},
        {"alphas": (float("inf"),)},
    ):
        with pytest.raises(ValueError):
            PcaCoxSettings(**bad)


def test_pca_truncation_is_exact() -> None:
    """The first k components of a larger fit are bit for bit those of a fit
    with k (same SVD, same sign rule), so tuning on the largest k and refitting
    with the chosen k agree; the scores are scikit-learn's transform."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 200)) @ np.diag(np.linspace(3.0, 0.5, 200))
    X = pd.DataFrame(x.astype(np.float32), columns=[f"{k}-1" for k in range(200)])
    large = fit_pca(X, 16)
    reference = PCA(n_components=16, svd_solver="full").fit(X.to_numpy(np.float64))
    np.testing.assert_allclose(
        large.scores(X), reference.transform(X.to_numpy(np.float64)), atol=1e-10
    )
    np.testing.assert_array_equal(
        large.explained_variance_ratio, reference.explained_variance_ratio_
    )
    for k in (1, 4, 8):
        small = fit_pca(X, k)
        np.testing.assert_array_equal(small.components, large.components[:k])
        np.testing.assert_array_equal(small.scores(X), large.scores(X, k))
    # Explained shares are those of the whole SVD (they sum to 1 over all).
    full = fit_pca(X, 60)
    assert full.explained_variance_ratio.sum() == pytest.approx(1.0, abs=1e-10)
    # Out-of-range k, NaN and other columns are refused.
    with pytest.raises(ValueError, match="n_components"):
        fit_pca(X, 61)
    with pytest.raises(ValueError, match="k must be"):
        large.scores(X, 17)
    with pytest.raises(ValueError, match="columns differ"):
        large.scores(X.iloc[:, ::-1])
    with pytest.raises(ValueError, match="finite"):
        fit_pca(X.mask(X > 4.0), 4)


def test_fit_cox_ridge_matches_sksurv() -> None:
    """Same coefficients, risks and survival as StandardScaler + scikit-survival
    (its own Breslow estimator where both are defined).

    The head is the in-house Newton solver
    (:class:`CoxRidgeProblem`), which converges further than
    scikit-survival (that one stops at a 1e-9 relative change of its loss), so
    the two agree to a fixed 1e-8, not to rounding."""
    rng = np.random.default_rng(6)
    n = 160
    Z = rng.normal(0.5, 2.0, size=(n, 6))
    eta = Z[:, 0] * 0.4 - Z[:, 2] * 0.3
    time = rng.exponential(900.0 * np.exp(-eta)) + 5.0
    event = rng.random(n) < 0.6
    y = make_structured_target(event, time)
    for alpha in (0.01, 1.0, 300.0):
        head = fit_cox_ridge(Z, event, time, alpha)
        scaler = StandardScaler().fit(Z)
        cox = CoxPHSurvivalAnalysis(alpha=alpha).fit(scaler.transform(Z), y)
        np.testing.assert_allclose(head.coef, cox.coef_, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(head.mean, scaler.mean_, rtol=1e-14)
        np.testing.assert_allclose(head.scale, scaler.scale_, rtol=1e-14)
        Z_new = rng.normal(0.5, 2.0, size=(20, 6))
        expected = cox.predict(scaler.transform(Z_new))
        np.testing.assert_allclose(head.linear_predictor(Z_new), expected, atol=1e-8)
        functions = cox.predict_survival_function(scaler.transform(Z_new))
        surv = head.survival(Z_new, list(_SURV_TIMES))
        for k, t in enumerate(_SURV_TIMES):
            values = np.array([float(fn(t)) for fn in functions])
            np.testing.assert_allclose(surv[:, k], values, atol=1e-8)
        assert head.warnings.counts == {kind: 0 for kind in WARNING_KINDS}
        assert head.train_lp_sd == pytest.approx(
            float(np.std(head.linear_predictor(Z)))
        )
    # A constant column keeps scale 1 (as StandardScaler); bad inputs raise.
    mean, scale = standardize_on_train(np.column_stack([Z[:, 0], np.ones(n)]))
    assert scale[1] == 1.0 and mean[1] == 1.0
    with pytest.raises(ValueError):
        fit_cox_ridge(Z, event, time, 0.0)
    with pytest.raises(ValueError):
        fit_cox_ridge(Z[:10], event, time, 1.0)
    with pytest.raises(ValueError):
        fit_cox_ridge(np.where(Z > 3.0, np.nan, Z), event, time, 1.0)
    with pytest.raises(ValueError, match="inputs"):
        fit_cox_ridge(Z, event, time, 1.0).linear_predictor(Z[:, :5])


# -----------------------------------------------------------------------------
# The arm through the runner.
# -----------------------------------------------------------------------------


def test_pca_cox_arm_runs(tmp_path: Path) -> None:
    """Predictions, survival, inner predictions, artifacts and params of every
    fold; the chosen point is the best of the inner grid."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(tmp_path, data, splits, [1, 2])

    predictions = read_predictions(store, "pca_cox")
    assert len(predictions) == 2 * data.n
    surv = predictions[[f"surv_{int(t)}" for t in _SURV_TIMES]].to_numpy()
    assert np.all((surv >= 0) & (surv <= 1))
    assert np.all(np.diff(surv, axis=1) <= 0)
    inner = read_inner_predictions(store, "pca_cox")
    assert len(inner) == sum(len(f["train_rids"]) for r in splits for f in splits[r])

    table = read_fold_table(store, "pca_cox")
    fits = pd.read_parquet(store.artifact_path("pca_cox", "fit"))
    coef = pd.read_parquet(store.artifact_path("pca_cox", "coef"))
    assert len(table) == len(fits) == 6
    for row, (_, fit) in zip(table.itertuples(), fits.iterrows(), strict=True):
        params = json.loads(row.params)
        assert params["k"] in _SETTINGS.n_components
        assert _SETTINGS.alphas[params["alpha_index"]] == params["alpha"]
        assert set(params["inner_c"]) == {str(k) for k in _SETTINGS.n_components}
        assert all(len(v) == len(_SETTINGS.alphas) for v in params["inner_c"].values())
        chosen = params["inner_c"][str(params["k"])][params["alpha_index"]]
        finite = [c for g in params["inner_c"].values() for c in g if c is not None]
        assert chosen == max(finite)
        assert params["n_inner_scored"] == 2 and params["n_inner_failed"] == 0
        assert set(params["warnings"]) == {*WARNING_KINDS, "other_messages"}
        assert fit["k"] == params["k"] and fit["alpha"] == params["alpha"]
        assert 0.0 < fit["var_pc1"] <= fit["var_k"] <= 1.0
        fold_coef = coef[
            (coef["rep"] == row.rep) & (coef["outer_fold"] == row.outer_fold)
        ]
        assert fold_coef["component"].tolist() == list(range(1, params["k"] + 1))
        assert fold_coef["lp_share"].sum() == pytest.approx(1.0)
        assert fold_coef["lp_share"].iloc[0] == pytest.approx(fit["lp_share_pc1"])
    assert set(coef.columns) == {
        "rep",
        "outer_fold",
        "mask_id",
        "seed",
        "component",
        "coef",
        "score_sd",
        "explained_variance_ratio",
        "lp_share",
    }
    assert cw_from_fold_table(table) > 0.6


def test_pca_fit_on_train_only(tmp_path: Path) -> None:
    """The PCA of a fit is the SVD of the train matrix alone (not of train and
    test together), and the test fold reaches nothing fitted: changing its
    proteome or its labels leaves the params, the artifacts and the inner
    predictions unchanged; only a changed proteome moves the test risks."""
    data, cohort = _data()
    splits = _splits(cohort)
    train, m = _train_fold(data, splits)
    arm = PcaCoxArm(_SETTINGS)
    model = arm.fit(train, {"k": 4, "alpha": 1.0, "alpha_index": 1}, -1)
    x = m.X_train.to_numpy(np.float64)
    centered = x - x.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    np.testing.assert_allclose(model.pca.mean, x.mean(axis=0), atol=1e-12)
    for j in range(4):
        cosine = abs(float(model.pca.components[j] @ vt[j]))
        assert cosine == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(
        model.pca.explained_variance_ratio[:4],
        singular[:4] ** 2 / float((singular**2).sum()),
        rtol=1e-10,
    )
    # The scores standardized by the head are those of the train rows only.
    scores = model.pca.scores(m.X_train, 4)
    np.testing.assert_allclose(model.head.mean, scores.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(model.head.scale, scores.std(axis=0), rtol=1e-12)
    # A PCA that had also seen the test rows would differ (the check has power).
    both = np.vstack([x, m.X_test.to_numpy(np.float64)])
    _, _, vt_both = np.linalg.svd(both - both.mean(axis=0), full_matrices=False)
    assert abs(float(model.pca.components[3] @ vt_both[3])) < 1.0 - 1e-6

    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for label in ("base", "proteome", "labels"):
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        store = _run(tmp_path / label, variant, splits, [1], outer_folds=[0])
        runs[label] = {
            "pred": read_predictions(store, "pca_cox"),
            "inner": read_inner_predictions(store, "pca_cox"),
            "table": read_fold_table(store, "pca_cox"),
            "coef": pd.read_parquet(store.artifact_path("pca_cox", "coef")),
            "fit": pd.read_parquet(store.artifact_path("pca_cox", "fit")),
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


def test_pca_cox_uses_fold_pipeline(tmp_path: Path) -> None:
    """The arm's choice and predictions are those of scikit-learn's PCA and
    scikit-survival's Cox ridge fitted by hand on the fold pipeline's
    matrices: inner grids on matrices preprocessed on each inner train, refit
    on the outer train; its survival equals scikit-survival's Breslow."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(tmp_path, data, splits, [1], outer_folds=[0])
    params = json.loads(read_fold_table(store, "pca_cox")["params"].iloc[0])
    stored = read_predictions(store, "pca_cox").set_index("RID")
    stored_inner = read_inner_predictions(store, "pca_cox")

    assert data.proteome is not None
    fold = splits[1][0]
    train = tuple(int(r) for r in fold["train_rids"])
    test = tuple(int(r) for r in fold["test_rids"])
    labels = data.labels
    ks = _SETTINGS.n_components
    alphas = _SETTINGS.alphas

    def by_hand(
        x_train: np.ndarray, y: np.ndarray, x_eval: np.ndarray, k: int, alpha: float
    ) -> tuple[np.ndarray, CoxPHSurvivalAnalysis, np.ndarray]:
        pca = PCA(n_components=max(ks), svd_solver="full").fit(x_train)
        s_tr = pca.transform(x_train)[:, :k]
        s_ev = pca.transform(x_eval)[:, :k]
        scaler = StandardScaler().fit(s_tr)
        cox = CoxPHSurvivalAnalysis(alpha=alpha).fit(scaler.transform(s_tr), y)
        return cox.predict(scaler.transform(s_ev)), cox, scaler.transform(s_ev)

    grid: dict[float, list[list[float]]] = {float(k): [] for k in ks}
    inner_matrices = []
    for j, inner in enumerate(fold["inner_folds"]):
        itrain = tuple(int(r) for r in inner["train_rids"])
        ival = tuple(int(r) for r in inner["val_rids"])
        mi = fold_matrices(data.proteome, FoldSpec(1, 0, j, itrain, ival))
        x_tr = mi.X_train.to_numpy(np.float64)
        x_val = mi.X_test.to_numpy(np.float64)
        inner_matrices.append((x_tr, x_val, itrain, ival))
        for k in ks:
            grid[float(k)].append(
                [
                    concordance(
                        _target(labels, ival),
                        by_hand(x_tr, _target(labels, itrain), x_val, k, a)[0],
                    )
                    for a in alphas
                ]
            )
    mean_grid = {k: np.mean(np.array(v), axis=0).tolist() for k, v in grid.items()}
    for k in ks:
        np.testing.assert_allclose(
            params["inner_c"][str(k)], mean_grid[float(k)], atol=1e-12
        )
    choice = best_grid_point([float(k) for k in ks], mean_grid)
    assert params["k"] == int(choice.l1_ratio)
    assert params["alpha_index"] == choice.alpha_index

    outer = fold_matrices(data.proteome, FoldSpec(1, 0, None, train, test))
    k, alpha = int(params["k"]), float(params["alpha"])
    expected, cox, s_test = by_hand(
        outer.X_train.to_numpy(np.float64),
        _target(labels, train),
        outer.X_test.to_numpy(np.float64),
        k,
        alpha,
    )
    np.testing.assert_allclose(
        stored.loc[list(test), "risk"].to_numpy(), expected, atol=1e-8
    )
    functions = cox.predict_survival_function(s_test)
    for t in _SURV_TIMES:
        values = np.array([float(fn(t)) for fn in functions])
        np.testing.assert_allclose(
            stored.loc[list(test), f"surv_{int(t)}"].to_numpy(), values, atol=1e-8
        )
    for j, (x_tr, x_val, itrain, ival) in enumerate(inner_matrices):
        rows = stored_inner[stored_inner["inner_fold"] == j].set_index("RID")
        np.testing.assert_allclose(
            rows.loc[list(ival), "risk"].to_numpy(),
            by_hand(x_tr, _target(labels, itrain), x_val, k, alpha)[0],
            atol=1e-8,
        )


def test_pca_cox_rejects_bad_inputs() -> None:
    """No proteome, a k or α outside the grid, a k beyond the inner train size
    (raised, never counted as a failed fold), or other columns."""
    data, cohort = _data(n=90)
    splits = _splits(cohort, seeds=(0,))
    train, m = _train_fold(data, splits)
    arm = PcaCoxArm(_SETTINGS)
    no_proteome = FoldData(1, 0, None, "train", train.rids, train.clinical)
    with pytest.raises(ValueError, match="no proteome"):
        arm.tune(no_proteome, (), np.random.default_rng(0))
    params = {"k": 4, "alpha": 10.0, "alpha_index": 2}
    model = arm.fit(train, params, -1)
    assert model.k == 4 and model.head.alpha == 10.0
    with pytest.raises(ValueError, match="grid"):
        arm.fit(train, {**params, "k": 5}, -1)
    with pytest.raises(ValueError, match="alpha_index"):
        arm.fit(train, {**params, "alpha": 1.0}, -1)
    reordered = FoldData(
        1, 0, None, "eval", train.rids, train.clinical, m.X_train.iloc[:, ::-1]
    )
    with pytest.raises(ValueError, match="columns differ"):
        arm.predict_risk(model, reordered)
    # A k larger than an inner train fold: tune raises instead of skipping.
    small = FoldData(
        1,
        0,
        0,
        "train",
        train.rids[:6],
        train.clinical.iloc[:6],
        m.X_train.iloc[:6],
        np.asarray(train.time)[:6],
        np.asarray(train.event)[:6],
    )
    with pytest.raises(ValueError, match="n_components"):
        arm.tune(train, (InnerFold(small, train),), np.random.default_rng(0))
    # A validation fold without events cannot be scored: every cell is NaN,
    # counted, and the first point of the grid (smallest k and α) is chosen.
    no_events = FoldData(
        1,
        0,
        0,
        "eval",
        train.rids,
        train.clinical,
        m.X_train,
        np.asarray(train.time),
        np.zeros(train.n, dtype=bool),
    )
    fallback = arm.tune(train, (InnerFold(train, no_events),), np.random.default_rng(0))
    assert (fallback["k"], fallback["alpha_index"]) == (2, 0)
    assert fallback["n_inner_scored"] == 0
    assert fallback["n_inner_failed"] == len(_SETTINGS.n_components) * len(
        _SETTINGS.alphas
    )


# -----------------------------------------------------------------------------
# The script on a synthetic project.
# -----------------------------------------------------------------------------


def _pca_project(root: Path, gate_open: bool) -> tuple[DictConfig, Path, pd.Series]:
    cfg, base_yaml, rids = _synthetic_project(root, gate_open)
    cfg.baseline.model = "pca_cox"
    cfg.baseline.ridge_alphas = [0.1, 1.0, 10.0, 100.0]
    cfg.baseline.pca_cox = OmegaConf.create({"n_components": [2, 4, 8]})
    cfg.baseline.outputs.dominant_axis_table = str(
        root / "reports" / "tables" / "dominant_axis.csv"
    )
    return cfg, base_yaml, rids


def test_train_baselines_script_pca_cox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script refuses to run before G0 (writing nothing), then runs the arm,
    logs the choice, the warnings and the PC1 check against an outcome-free
    reference computed independently, with aggregates only."""
    script = _load_script(monkeypatch)
    closed_cfg, closed_base, _ = _pca_project(tmp_path / "closed", False)
    with pytest.raises(G0NotPassedError):
        script.run_pca_cox_arm(closed_cfg, base_yaml=closed_base)
    assert not (tmp_path / "closed" / "data" / "processed" / "predictions").exists()
    assert not (tmp_path / "closed" / "reports").exists()

    cfg, base_yaml, rids = _pca_project(tmp_path / "open", True)
    summary = script.run_pca_cox_arm(cfg, base_yaml=base_yaml)
    assert summary.n_units == 5
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    table = read_fold_table(store, "pca_cox")
    assert len(table) == 5 and table["c_harrell"].notna().all()
    log_path = Path(str(cfg.baseline.outputs.arm_log).format(arm="pca_cox"))
    log = log_path.read_text(encoding="utf-8")
    assert "(k, alpha) chosen by mean inner C" in log
    assert "Warnings raised by the Cox ridge fits" in log
    assert "Weight of PC1" in log
    assert "components 5-8" in log  # share of the last block of the k grid
    assert "Univariate association with conversion" in log
    assert "PC5" in log and "not in the covariates" in log  # no tau here
    assert "check skipped" in log  # no dominant-axis table yet
    assert log.count("\n   1    ") >= 5  # one line per fold of repetition 1
    assert "G0 passed" in log

    # An outcome-free reference of PC1's variance share (the dominant-axis
    # functions on the same fold matrices): the rerun matches it.
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    rows = []
    for fold in load_repeated_splits(cfg)[1]:
        spec = FoldSpec(
            1,
            int(fold["outer_fold"]),
            None,
            tuple(int(r) for r in fold["train_rids"]),
            tuple(int(r) for r in fold["test_rids"]),
        )
        x = fold_matrices(data.proteome, spec).X_train.to_numpy(np.float64)
        rows.append(
            {
                "rep": 1,
                "outer_fold": spec.outer,
                "mask": "expert_tau1",
                "var_pc1": float(principal_axes(x, 1).explained_variance_ratio[0]),
            }
        )
    reference = Path(cfg.baseline.outputs.dominant_axis_table)
    reference.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(reference, index=False)
    script.run_pca_cox_arm(cfg, base_yaml=base_yaml)
    log = log_path.read_text(encoding="utf-8")
    assert "5 outer folds: max |difference|" in log and "MATCH" in log
    assert read_fold_table(store, "pca_cox").equals(table)

    tokens_rids = {str(int(r)) for r in rids}
    for path in (log_path, store.fold_table_path("pca_cox")):
        text = path.read_text(encoding="utf-8")
        assert not text.count("\r"), path.name
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not tokens_rids & tokens, f"{path.name} contains patient identifiers"


# -----------------------------------------------------------------------------
# Real run (skipped without the written outputs; aggregates only).
# -----------------------------------------------------------------------------


def test_real_pca_cox_outputs() -> None:
    """The written fold table: the 25 folds, every metric
    estimable, a valid (k, α) per fold; with the artifacts, k coefficients per
    fold and PC1's variance share in the dominant-axis range."""
    if not _FOLD_TABLE.exists():
        pytest.skip("pca_cox fold table not present.")
    store = PredictionStore(
        _ROOT / "data" / "processed" / "predictions", _FOLD_TABLE.parent
    )
    table = read_fold_table(store, "pca_cox")
    assert len(table) == 25
    assert sorted(table["rep"].unique()) == [1, 2, 3, 4, 5]
    assert set(table["n_test"]) == {67, 68}
    assert (table.groupby("rep")["n_test"].sum() == 339).all()
    assert (table.groupby("rep")["n_events"].sum() == 170).all()
    assert table[["c_harrell", "uno_c", "auc_24", "auc_36"]].notna().all().all()
    for raw in table["params"]:
        params = json.loads(raw)
        assert params["k"] in PCA_COMPONENTS
        assert COX_RIDGE_ALPHAS[params["alpha_index"]] == params["alpha"]
    fit_path = store.artifact_path("pca_cox", "fit")
    if not fit_path.exists():
        return
    fits = pd.read_parquet(fit_path)
    assert len(fits) == 25
    # PC1 explains 18.6-20.3% of the train variance (dominant-axis table, 25 folds).
    assert fits["var_pc1"].between(0.18, 0.21).all()
    coef = pd.read_parquet(store.artifact_path("pca_cox", "coef"))
    counts = coef.groupby(["rep", "outer_fold"]).size()
    assert (counts == fits.set_index(["rep", "outer_fold"])["k"]).all()
