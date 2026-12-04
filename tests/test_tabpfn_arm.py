"""Tests of TabPFN on the interval table (arm ``tabpfn_interval``).

Most tests run the arm with a stand-in classifier factory (a deterministic
logistic regression on the same pooled table), which exercises the arm's own
logic quickly: the grid choice, the memoized forward pass, the reuse of the
tuning fits for the inner predictions, the anti-leakage contract, the check
of t_k, the permutation importance and the script. Three tests use the pinned
TabPFN weights on a tiny synthetic table and skip without them: offline,
deterministic, and cached predictions equal to uncached ones.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LogisticRegression

from tests.test_coxnet import _data, _splits, _synthetic_project
from tests.test_interval_arms import _interval_options
from tests.test_nested_cv import _scrambled, _store
from tfm.data.fold_pipeline import FoldSpec, fold_matrices
from tfm.evaluation.metrics import concordance
from tfm.models.tabpfn_arm import (
    IMPORTANCE_STREAM,
    FitCheck,
    TabPFNConfig,
    TabPFNFactory,
    TabPFNIntervalArm,
    TabPFNModel,
    TabPFNSettings,
    TimeColumnNotNumericalError,
    permutation_importance,
)
from tfm.models.tabpfn_local import (
    ModelSpec,
    block_network,
    make_synthetic_interval_table,
)
from tfm.models.tabpfn_survival import predict_at, risk_from_survival
from tfm.training.nested_cv import (
    G0NotPassedError,
    PredictionStore,
    outer_fold_data,
    read_fold_table,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
)
from tfm.utils.io import project_root

_ROOT = project_root()
_SCRIPT = _ROOT / "scripts" / "07_run_tabpfn.py"
_MODEL_YAML = _ROOT / "configs" / "model" / "tabpfn.yaml"

_FAKE_MODEL = TabPFNModel(
    key="m",
    spec=ModelSpec("m", "V2_5", "none.ckpt", "0" * 64),
    n_estimators=1,
    feature_subsampling="time_first",
    ignore_pretraining_limits=False,
)
_CONFIGS = (
    TabPFNConfig("lr_all", "m", "all"),
    TabPFNConfig("lr_k10", "m", "10"),
    TabPFNConfig("lr_k40", "m", "40"),
)


def _settings(**overrides: Any) -> TabPFNSettings:
    values: dict[str, Any] = {
        "configs": _CONFIGS,
        "models": (_FAKE_MODEL,),
        "weights_dir": "unused",
        "seed": 42,
    }
    values.update(overrides)
    return TabPFNSettings(**values)


class _Counting:
    """A classifier that counts its forward passes."""

    def __init__(self, factory: FakeFactory, C: float) -> None:
        self._factory = factory
        self._model = LogisticRegression(C=C, max_iter=5000)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> _Counting:
        self._factory.n_fits += 1
        self._model.fit(X.to_numpy(dtype=np.float64), y)
        return self

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self._model.classes_)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._factory.n_forward += 1
        return np.asarray(self._model.predict_proba(X.to_numpy(dtype=np.float64)))


class FakeFactory:
    """Deterministic stand-in for TabPFN (same table, same interface)."""

    identity = "fake_logistic"

    def __init__(self, modality: str = "numerical", C: float = 0.05) -> None:
        self.modality = modality
        self.C = C
        self.n_builds = 0
        self.n_fits = 0
        self.n_forward = 0
        self.fit_modes: list[str | None] = []

    def prepare(self) -> dict[str, str]:
        return {"none.ckpt": "0" * 64}

    def build(self, model: TabPFNModel, *, fit_mode: str | None = None) -> Any:
        del model
        self.n_builds += 1
        self.fit_modes.append(fit_mode)
        return _Counting(self, self.C)

    def check(self, clf: Any, n_columns: int) -> FitCheck:
        del clf, n_columns
        return FitCheck(self.modality, 1, 1)

    def context(self) -> contextlib.AbstractContextManager[Any]:
        return contextlib.nullcontext()

    def release(self) -> None:
        pass

    def memory_gb(self) -> float | None:
        return None


def _run_arm(
    tmp: Path,
    arm: TabPFNIntervalArm,
    data: Any,
    splits: dict[int, Any],
    **kwargs: Any,
) -> PredictionStore:
    store = _store(tmp)
    run_nested_cv(
        arm,
        splits,
        [1],
        data=data,
        store=store,
        options=_interval_options(),
        outer_folds=[0],
        **kwargs,
    )
    return store


_TIMING = ["fit_seconds", "predict_seconds"]


# -----------------------------------------------------------------------------
# Settings.
# -----------------------------------------------------------------------------


def _model_cfg() -> DictConfig:
    cfg = OmegaConf.create(
        {"seed": 42, "paths": {"external": "ext"}, "model": OmegaConf.load(_MODEL_YAML)}
    )
    return cfg.model  # type: ignore[no-any-return]


def test_tabpfn_settings_follow_the_preregistration() -> None:
    """The five preregistered configurations, the pinned models and the cache."""
    settings = TabPFNSettings.from_config(_model_cfg(), weights_dir="w")
    assert [(c.name, c.model, c.option) for c in settings.configs] == [
        ("v3_5_all", "tabpfn_v3_5", "all"),
        ("v2_5_k250", "realtabpfn_v2_5", "250"),
        ("v2_5_k500", "realtabpfn_v2_5", "500"),
        ("v2_5_k1000", "realtabpfn_v2_5", "1000"),
        ("v2_5_k2000", "realtabpfn_v2_5", "2000"),
    ]
    v35, v25 = settings.model("tabpfn_v3_5"), settings.model("realtabpfn_v2_5")
    assert (v35.n_estimators, v35.ignore_pretraining_limits) == (10, False)
    assert (v25.n_estimators, v25.ignore_pretraining_limits) == (8, True)
    assert v35.feature_subsampling == v25.feature_subsampling == "time_first"
    assert v35.spec.sha256.startswith("ece4d67e")
    assert v25.spec.sha256.startswith("5d7170e2")
    assert settings.seed == 42 and settings.package_version == "10.2.0"
    assert settings.max_batched_estimator_rows == 0
    assert settings.extra_times == (730.0, 1095.0)
    assert settings.reuse_tuning_fits
    assert settings.importance_fit_mode == "fit_with_cache"
    assert settings.kv_cache_precision == "auto"
    config = settings.as_config()
    assert json.loads(json.dumps(config)) == config
    assert "weights_dir" not in config  # machine-specific; the sha256 identify
    assert settings.config("v2_5_k500").option == "500"
    with pytest.raises(ValueError, match="Unknown TabPFN configuration"):
        settings.config("nope")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"configs": ()}, "at least one"),
        ({"configs": (_CONFIGS[0], _CONFIGS[0])}, "repeated"),
        ({"configs": (TabPFNConfig("a", "zzz", "all"),)}, "unknown model"),
        ({"configs": (TabPFNConfig("a", "m", "-3"),)}, "feature option"),
        ({"extra_times": (730.0, -1.0)}, "positive days"),
        ({"device": "tpu"}, "Unknown device"),
    ],
)
def test_tabpfn_settings_reject_bad_values(
    overrides: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _settings(**overrides)


# -----------------------------------------------------------------------------
# The arm (stand-in classifier).
# -----------------------------------------------------------------------------


def test_tabpfn_arm_chooses_by_mean_inner_c(tmp_path: Path) -> None:
    """The grid is scored on every inner fold; the best mean wins (first on
    ties); survival is monotone; one forward pass per test fold."""
    data, cohort = _data()
    splits = _splits(cohort)
    factory = FakeFactory()
    arm = TabPFNIntervalArm(_settings(), factory=factory)
    store = _run_arm(tmp_path, arm, data, splits)
    table = read_fold_table(store, "tabpfn_interval")
    assert len(table) == 1
    params = json.loads(str(table["params"].iloc[0]))
    means = [params["configs"][c.name]["mean_c"] for c in _CONFIGS]
    best = max(m for m in means if m is not None)
    assert params["config"] == _CONFIGS[means.index(best)].name
    assert params["inner_c"] == pytest.approx(best)
    for c in _CONFIGS:
        stats = params["configs"][c.name]
        assert len(stats["fold_c"]) == 2  # the two inner folds of the fixture
        assert np.nanmean(
            [np.nan if v is None else v for v in stats["fold_c"]]
        ) == pytest.approx(stats["mean_c"])
    assert params["n_inner_failed"] == 0

    predictions = read_predictions(store, "tabpfn_interval")
    surv_cols = sorted(
        (c for c in predictions.columns if c.startswith("surv_")),
        key=lambda c: float(c[5:]),
    )
    assert {"surv_730", "surv_1095"} <= set(surv_cols)
    fits = pd.read_parquet(store.artifact_path("tabpfn_interval", "fit"))
    boundaries = [float(fits[f"t{k}_days"].iloc[0]) for k in range(1, 5)]
    boundary_cols = [f"surv_{t:g}" for t in boundaries]
    values = predictions[[c for c in boundary_cols if c in predictions]].to_numpy()
    assert np.all((values >= 0) & (values <= 1))
    assert np.all(np.diff(values, axis=1) <= 1e-12)
    assert fits["time_modality"].iloc[0] == "numerical"
    assert int(fits["n_forward_passes"].iloc[0]) == 1
    assert not bool(fits["reused"].iloc[0])
    preselection = pd.read_parquet(
        store.artifact_path("tabpfn_interval", "preselection")
    )
    assert len(preselection) == data.proteome.X_log2.shape[1]


def test_reuse_of_tuning_fits_equals_a_refit(tmp_path: Path) -> None:
    """Serving the inner predictions from the tuning fits gives exactly the
    refitted ones, with fewer fits."""
    data, cohort = _data()
    splits = _splits(cohort)
    runs = {}
    for reuse in (True, False):
        factory = FakeFactory()
        arm = TabPFNIntervalArm(_settings(reuse_tuning_fits=reuse), factory=factory)
        store = _run_arm(tmp_path / str(reuse), arm, data, splits)
        runs[reuse] = (factory, store)
    (f_on, s_on), (f_off, s_off) = runs[True], runs[False]
    assert_frame_equal(
        read_inner_predictions(s_on, "tabpfn_interval"),
        read_inner_predictions(s_off, "tabpfn_interval"),
    )
    assert_frame_equal(
        read_predictions(s_on, "tabpfn_interval"),
        read_predictions(s_off, "tabpfn_interval"),
    )
    n_inner = 2
    assert f_off.n_fits - f_on.n_fits == n_inner
    assert f_off.n_forward - f_on.n_forward == n_inner


def test_predict_survival_off_and_on_the_boundaries(tmp_path: Path) -> None:
    """At the boundaries the clipped curve; at 730 and 1,095 days 1 − p̂(x, t)
    of the classifier, unclipped; r̂ is the mean of 1 − Ŝ at the boundaries."""
    data, cohort = _data()
    splits = _splits(cohort)
    arm = TabPFNIntervalArm(_settings(), factory=FakeFactory())
    train, test = outer_fold_data(data, splits, 1, 0, _interval_options())
    fit = arm.fit(train, {"config": "lr_k10"}, -1)
    blind = test.without_outcomes()
    risk = arm.predict_risk(fit, blind)
    times = sorted([*fit.boundaries.tolist(), 730.0, 1095.0])
    surv = arm.predict_survival(fit, blind, times)
    assert fit.clf is not None
    direct = predict_at(fit.clf, test.X.iloc[:, fit.positions], times)
    for j, t in enumerate(times):
        if t in (730.0, 1095.0):
            np.testing.assert_allclose(surv[:, j], 1.0 - direct[:, j], atol=1e-12)
    at_bounds = surv[:, [times.index(t) for t in fit.boundaries.tolist()]]
    np.testing.assert_allclose(risk, risk_from_survival(at_bounds), atol=1e-12)
    clipped = 1.0 - np.maximum.accumulate(
        direct[:, [times.index(t) for t in fit.boundaries.tolist()]], axis=1
    )
    np.testing.assert_allclose(at_bounds, clipped, atol=1e-12)
    assert len(fit.predict_seconds) == 1  # risk and survival: one forward pass


@pytest.mark.parametrize("what", ["proteome", "labels"])
def test_tabpfn_arm_no_leakage(tmp_path: Path, what: str) -> None:
    """Changing the test fold's proteome or labels leaves the choice, the inner
    predictions and every artifact unchanged; only a changed proteome moves the
    test predictions."""
    data, cohort = _data()
    splits = _splits(cohort)
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    stores = {}
    for label, variant in (("base", data), (what, _scrambled(data, test_rids, what))):
        arm = TabPFNIntervalArm(_settings(), factory=FakeFactory())
        stores[label] = _run_arm(tmp_path / label, arm, variant, splits)
    base, changed = stores["base"], stores[what]
    a, b = read_fold_table(base, "tabpfn_interval"), read_fold_table(
        changed, "tabpfn_interval"
    )
    pa = json.loads(str(a["params"].iloc[0]))
    pb = json.loads(str(b["params"].iloc[0]))
    for params in (pa, pb):
        for stats in params["configs"].values():
            stats.pop("fit_seconds")
            stats.pop("predict_seconds")
    assert pa == pb
    assert_frame_equal(
        read_inner_predictions(base, "tabpfn_interval"),
        read_inner_predictions(changed, "tabpfn_interval"),
    )
    for key in ("fit", "preselection"):
        fa = pd.read_parquet(base.artifact_path("tabpfn_interval", key))
        fb = pd.read_parquet(changed.artifact_path("tabpfn_interval", key))
        drop = [c for c in (*_TIMING, "test_clip_fraction") if c in fa.columns]
        assert_frame_equal(fa.drop(columns=drop), fb.drop(columns=drop))
    pred_a = read_predictions(base, "tabpfn_interval")
    pred_b = read_predictions(changed, "tabpfn_interval")
    if what == "labels":
        assert_frame_equal(pred_a, pred_b)
    else:
        assert not np.allclose(pred_a["risk"], pred_b["risk"])


def test_time_column_must_be_numerical(tmp_path: Path) -> None:
    """A fit whose t_k is not numerical stops the arm (plan B is an ADR)."""
    data, cohort = _data()
    splits = _splits(cohort)
    arm = TabPFNIntervalArm(_settings(), factory=FakeFactory(modality="categorical"))
    with pytest.raises(TimeColumnNotNumericalError, match="plan B"):
        _run_arm(tmp_path, arm, data, splits)


def test_outer_fold_data_matches_the_runner() -> None:
    """The helper builds the outer fold exactly as the runner does."""
    data, cohort = _data()
    splits = _splits(cohort)
    options = _interval_options()
    train, test = outer_fold_data(data, splits, 1, 0, options)
    fold = splits[1][0]
    assert list(train.rids) == [int(r) for r in fold["train_rids"]]
    assert list(test.rids) == [int(r) for r in fold["test_rids"]]
    assert train.inner is None and test.role == "eval"
    assert data.proteome is not None
    matrices = fold_matrices(
        data.proteome,
        FoldSpec(1, 0, None, tuple(train.rids), tuple(test.rids)),
        remove_pc1=False,
        cache_root=None,
    )
    assert train.X is not None and test.X is not None
    assert_frame_equal(train.X, matrices.X_train)
    assert_frame_equal(test.X, matrices.X_test)
    np.testing.assert_array_equal(
        test.time, data.labels.loc[list(test.rids), "time"].to_numpy()
    )
    with pytest.raises(ValueError, match="Repetition 9"):
        outer_fold_data(data, splits, 9, 0, options)


# -----------------------------------------------------------------------------
# Permutation importance (stand-in classifier).
# -----------------------------------------------------------------------------


def test_permutation_importance(tmp_path: Path) -> None:
    """Baseline equals the stored risk; the top proteins by |z|; proteins
    outside the configuration have importance 0; each drop is C(base) −
    C(permuted) with the documented permutation; deterministic."""
    data, cohort = _data()
    splits = _splits(cohort)
    factory = FakeFactory()
    arm = TabPFNIntervalArm(_settings(), factory=factory)
    store = _run_arm(tmp_path, arm, data, splits)
    train, test = outer_fold_data(data, splits, 1, 0, _interval_options())
    predictions = read_predictions(store, "tabpfn_interval")
    stored = (
        predictions[predictions["seed"] == -1]
        .set_index("RID")["risk"]
        .loc[list(test.rids)]
        .to_numpy()
    )
    chosen = json.loads(
        str(read_fold_table(store, "tabpfn_interval")["params"].iloc[0])
    )
    result = permutation_importance(
        arm, train, test, chosen, n_proteins=15, seed=42, stored_risk=stored
    )
    assert result.max_abs_diff_vs_store is not None
    assert result.max_abs_diff_vs_store <= 1e-12
    assert factory.fit_modes[-1] == "fit_with_cache"
    table = result.table
    assert list(table["rank"]) == list(range(1, 16))
    assert test.X is not None
    preselection = pd.read_parquet(
        store.artifact_path("tabpfn_interval", "preselection")
    )
    expected = preselection.sort_values("rank")["protein"].head(15).tolist()
    assert table["protein"].tolist() == expected
    assert result.c_base == pytest.approx(concordance(test.y, stored))

    forced = permutation_importance(
        arm, train, test, {"config": "lr_k10"}, n_proteins=15, seed=42
    )
    outside = forced.table[~forced.table["in_model"]]
    assert len(outside) == 5 and (outside["drop"] == 0.0).all()
    assert forced.n_predicted == 10
    inside = forced.table[forced.table["in_model"]]
    np.testing.assert_allclose(
        inside["drop"], forced.c_base - inside["c_perm"], atol=1e-15
    )
    # One drop recomputed by hand with the documented permutation.
    first = inside.iloc[0]
    column = list(test.X.columns).index(first["protein"])
    rng = np.random.default_rng(
        np.random.SeedSequence([42, IMPORTANCE_STREAM, 1, 0, int(first["rank"])])
    )
    permuted = test.X.copy()
    permuted.iloc[:, column] = permuted.iloc[:, column].to_numpy()[
        rng.permutation(test.n)
    ]
    fit = arm.fit(train, {"config": "lr_k10"}, -1)
    surv, _ = fit.survival(permuted, memoize=False)
    c_perm = concordance(test.y, risk_from_survival(surv))
    assert first["c_perm"] == pytest.approx(c_perm, abs=1e-12)
    again = permutation_importance(
        arm, train, test, {"config": "lr_k10"}, n_proteins=15, seed=42
    )
    assert_frame_equal(again.table, forced.table)


# -----------------------------------------------------------------------------
# Real TabPFN on a tiny synthetic table (skipped without the weights).
# -----------------------------------------------------------------------------


def _weights_dir() -> Path | None:
    value = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if not value:
        return None
    folder = Path(value)
    cfg = OmegaConf.load(_MODEL_YAML)
    files = [str(m.file) for m in cfg.models.values()]
    return folder if all((folder / f).is_file() for f in files) else None


_WEIGHTS = _weights_dir()
needs_weights = pytest.mark.skipif(
    _WEIGHTS is None, reason="pinned TabPFN weights not found in TABPFN_MODEL_CACHE_DIR"
)


def _real_settings() -> TabPFNSettings:
    assert _WEIGHTS is not None
    return TabPFNSettings.from_config(_model_cfg(), weights_dir=str(_WEIGHTS))


def _tiny_table() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    table = make_synthetic_interval_table(
        n_features=12,
        n_train_patients=40,
        n_test_patients=6,
        boundaries=[1.2, 2.0, 2.8, 4.0],
        censor_low_years=2.0,
        censor_high_years=8.0,
        seed=3,
    )
    return (
        pd.DataFrame(table.x_train, columns=table.columns),
        table.y_train,
        pd.DataFrame(table.x_test, columns=table.columns),
    )


@needs_weights
@pytest.mark.parametrize("key", ["tabpfn_v3_5", "realtabpfn_v2_5"])
def test_tabpfn_runs_offline(key: str) -> None:
    """The factory's classifiers fit and predict with the network blocked,
    type t_k as numerical, and every member sees it."""
    settings = _real_settings()
    factory = TabPFNFactory(settings)
    digests = factory.prepare()
    assert set(digests) == {m.spec.file for m in settings.models}
    x_train, y_train, x_test = _tiny_table()
    clf = factory.build(settings.model(key))
    with block_network() as guard, factory.context():
        clf.fit(x_train, y_train)
        proba = clf.predict_proba(x_test)
    assert guard.attempts == []
    check = factory.check(clf, x_train.shape[1])
    assert check.time_modality == "numerical"
    assert check.members_seeing_time == check.n_members
    assert proba.shape == (len(x_test), 2)


@needs_weights
def test_tabpfn_deterministic() -> None:
    """Two fits with the pinned seed give identical probabilities."""
    settings = _real_settings()
    factory = TabPFNFactory(settings)
    factory.prepare()
    x_train, y_train, x_test = _tiny_table()
    probas = []
    for _ in range(2):
        clf = factory.build(settings.model("realtabpfn_v2_5"))
        with factory.context():
            clf.fit(x_train, y_train)
            probas.append(np.asarray(clf.predict_proba(x_test)))
    np.testing.assert_array_equal(probas[0], probas[1])


@needs_weights
@pytest.mark.parametrize("key", ["tabpfn_v3_5", "realtabpfn_v2_5"])
def test_cached_predictions_agree(key: str) -> None:
    """``fit_with_cache`` with ``kv_cache_precision='auto'`` predicts what the
    default fit predicts (the importance refit relies on it)."""
    settings = _real_settings()
    factory = TabPFNFactory(settings)
    factory.prepare()
    x_train, y_train, x_test = _tiny_table()
    out = {}
    for mode in (None, "fit_with_cache"):
        clf = factory.build(settings.model(key), fit_mode=mode)
        with factory.context():
            clf.fit(x_train, y_train)
            out[mode] = np.asarray(clf.predict_proba(x_test))
    np.testing.assert_allclose(out["fit_with_cache"], out[None], rtol=0, atol=1e-6)


# -----------------------------------------------------------------------------
# The script (stand-in classifier).
# -----------------------------------------------------------------------------


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_tabpfn", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _script_cfg(cfg: DictConfig, root: Path, **run: Any) -> DictConfig:
    model = OmegaConf.load(_MODEL_YAML)
    model.weights_dir = "unused"
    model.arm.configs = [
        {"name": "lr_all", "model": "tabpfn_v3_5", "features": "all"},
        {"name": "lr_k10", "model": "realtabpfn_v2_5", "features": 10},
        {"name": "lr_k40", "model": "realtabpfn_v2_5", "features": 40},
    ]
    model.permutation_importance.n_proteins = 8
    logs, tables = root / "reports" / "logs", root / "reports" / "tables"
    block = {
        "reps": [1],
        "outer_folds": [0, 1],
        "store_mode": "merge",
        "resume": True,
        "n_jobs": 1,
        "survival_times_days": [730, 1095],
        "first_fold_check": True,
        "max_projected_hours": 72,
        "importance": True,
        "outputs": {
            "arm_log": str(logs / "tabpfn_interval.txt"),
            "importance_table": str(tables / "tabpfn_importance.parquet"),
            "importance_log": str(logs / "tabpfn_importance.txt"),
            "importance_checkpoints": str(root / "data" / "interim" / "imp"),
        },
    }
    block.update(run)
    merged = OmegaConf.merge(cfg, {"tabpfn_run": block})
    assert isinstance(merged, DictConfig)
    OmegaConf.update(merged, "model", model, merge=False)
    return merged


def test_run_tabpfn_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """G0 refusal writes nothing; the first fold runs alone and projects the
    arm; stored units are not rerun; importance is written and checkpointed;
    logs hold aggregates only; a projection above the threshold stops it."""
    script = _load_script(monkeypatch)
    closed, closed_base, _ = _synthetic_project(tmp_path / "closed", False)
    with pytest.raises(G0NotPassedError):
        script.run_tabpfn(
            _script_cfg(closed, tmp_path / "closed"),
            base_yaml=closed_base,
            factory=FakeFactory(),
        )
    assert not (tmp_path / "closed" / "data" / "processed" / "predictions").exists()
    assert not (tmp_path / "closed" / "reports").exists()

    root = tmp_path / "open"
    cfg, base_yaml, rids = _synthetic_project(root, True)
    run_cfg = _script_cfg(cfg, root)
    out = script.run_tabpfn(run_cfg, base_yaml=base_yaml, factory=FakeFactory())
    assert [s.n_units for s in out["summaries"]] == [1, 1]
    assert out["projection_hours"] is not None and out["projection_hours"] > 0
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    table = read_fold_table(store, "tabpfn_interval")
    assert len(table) == 2 and table["c_harrell"].notna().all()
    importance = out["importance"]
    assert len(importance) == 2 * 8
    assert set(importance.columns) >= {
        "rep",
        "outer_fold",
        "protein",
        "drop",
        "in_model",
    }
    log = (root / "reports" / "logs" / "tabpfn_interval.txt").read_text(
        encoding="utf-8"
    )
    for needle in ("G0 passed", "First outer fold", "projected", "C_w", "numerical"):
        assert needle in log, needle
    imp_log = (root / "reports" / "logs" / "tabpfn_importance.txt").read_text(
        encoding="utf-8"
    )
    assert "mean drop" in imp_log
    tokens = {str(int(r)) for r in rids}
    for path in (
        root / "reports" / "logs" / "tabpfn_interval.txt",
        root / "reports" / "logs" / "tabpfn_importance.txt",
        store.fold_table_path("tabpfn_interval"),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\r" not in text
        words = text.replace(",", " ").replace("[", " ").replace("]", " ").split()
        assert not tokens & set(words), f"{path.name} contains patient identifiers"
    assert not tokens & {str(v) for v in importance.astype(str).to_numpy().ravel()}

    # A second call reruns nothing and reads the importance from its checkpoints.
    factory = FakeFactory()
    again = script.run_tabpfn(run_cfg, base_yaml=base_yaml, factory=factory)
    assert again["summaries"] == [] and factory.n_fits == 0
    assert_frame_equal(again["importance"], importance)

    # A projection above the threshold stops after the first fold.
    stop_root = tmp_path / "stop"
    stop_cfg, stop_base, _ = _synthetic_project(stop_root, True)
    with pytest.raises(script.ProjectionExceededError, match="plan B"):
        script.run_tabpfn(
            _script_cfg(stop_cfg, stop_root, max_projected_hours=1e-9),
            base_yaml=stop_base,
            factory=FakeFactory(),
        )
    stop_store = PredictionStore(
        Path(stop_cfg.data.outputs.predictions_dir),
        Path(stop_cfg.data.outputs.fold_tables_dir),
    )
    assert len(read_fold_table(stop_store, "tabpfn_interval")) == 1
    assert "projected" in (
        stop_root / "reports" / "logs" / "tabpfn_interval.txt"
    ).read_text(encoding="utf-8")
