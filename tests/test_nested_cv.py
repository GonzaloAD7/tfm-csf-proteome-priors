"""Tests of the generic nested-CV runner and prediction store.

Everything runs on synthetic cohorts (clinical covariates from
``tests/test_baselines.py``; a small log2 matrix with plate effects for the
proteomic arm), except the last two tests, which read the real cohort and skip
when the data are absent. Assertion messages give counts, never RIDs.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal

from tests.test_baselines import _make_cohort, _make_splits
from tfm.data.fold_pipeline import FoldInputs, file_sha256
from tfm.data.outcomes import CENSOR_COLUMNS
from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.metrics import (
    concordance,
    make_structured_target,
    time_dependent_auc,
    uno_c,
    within_fold_concordance,
)
from tfm.models.baselines import (
    ClinicalCoxBaseline,
    run_clinical_baseline_cv,
    select_ridge_alpha,
)
from tfm.training.nested_cv import (
    FOLD_TABLE_COLUMNS,
    INNER_KEYS,
    NO_MASK,
    PREDICTION_KEYS,
    SEED_AVERAGE,
    Arm,
    CohortData,
    EvalSettings,
    FoldData,
    G0Gate,
    G0NotPassedError,
    InnerFold,
    PredictionStore,
    RunnerOptions,
    cw_from_fold_table,
    cw_from_predictions,
    format_run_summary,
    g0_gate,
    load_cohort_data,
    make_cohort_data,
    read_fold_table,
    read_g0_gate,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
    runner_options_from_config,
    score_fold,
    store_from_config,
    surv_column,
    surv_days,
    verify_store,
)
from tfm.utils.io import project_root

_ROOT = Path(__file__).resolve().parents[1]
_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
_MONTH_DAYS = 30.4375
_PLATES = tuple(f"P{k:02d}" for k in range(5))


# -----------------------------------------------------------------------------
# Synthetic cohort, splits, options and store.
# -----------------------------------------------------------------------------


def _synthetic_proteome(rids: np.ndarray, n_proteins: int = 30) -> FoldInputs:
    """Log2-like matrix with plate effects and NaN cells for the given RIDs."""
    rng = np.random.default_rng(5)
    n = len(rids)
    plate_idx = rng.permutation(np.arange(n) % len(_PLATES))
    values = (
        rng.normal(10.0, 0.5, size=n_proteins)
        + rng.normal(0.0, 0.4, size=(len(_PLATES), n_proteins))[plate_idx]
        + np.outer(rng.normal(size=n), rng.normal(0.8, 0.2, size=n_proteins))
        + rng.normal(size=(n, n_proteins))
    )
    values[rng.random(values.shape) < 0.03] = np.nan
    order = rng.permutation(n)
    index = pd.Index(np.asarray(rids)[order].astype(np.int64), name="RID")
    X = pd.DataFrame(
        values[order],
        index=index,
        columns=pd.Index([f"S{k:04d}-1" for k in range(n_proteins)], name="SeqId"),
    )
    batch = pd.Series(
        np.asarray(_PLATES)[plate_idx][order], index=index, dtype="string"
    )
    return FoldInputs(X_log2=X, batch=batch, input_sha256="synthetic")


def _cohort(
    n: int = 150, seed: int = 0, *, proteome: bool = False
) -> tuple[CohortData, pd.DataFrame, pd.DataFrame]:
    """Synthetic cohort as ``(CohortData, covariates, cohort)``."""
    covariates, cohort = _make_cohort(n=n, seed=seed)
    rids = cohort["RID"].to_numpy()
    event = cohort["event"].to_numpy()
    time = cohort["time_to_event_days"].to_numpy()
    rng = np.random.default_rng(seed + 100)
    data = make_cohort_data(
        rids,
        time,
        event,
        covariates,
        censor_time=time + 400.0 * event,
        slope=np.where(rng.random(n) < 0.9, rng.normal(0.3, 0.5, size=n), np.nan),
        proteome=_synthetic_proteome(rids) if proteome else None,
    )
    return data, covariates, cohort


def _splits(cohort: pd.DataFrame, seeds: tuple[int, ...] = (0, 7)) -> dict[int, Any]:
    """Repetition → nested-CV folds (3 outer × 2 inner), one per seed."""
    return {
        rep: _make_splits(cohort, n_outer=3, n_inner=2, seed=seed)
        for rep, seed in enumerate(seeds, start=1)
    }


def _options(**overrides: Any) -> RunnerOptions:
    settings: dict[str, Any] = {
        "eval": EvalSettings(
            uno_tau_days=1461.0, auc_days={"auc_24": 730.0, "auc_36": 1095.0}
        ),
        "base_seed": 42,
    }
    settings.update(overrides)
    return RunnerOptions(**settings)


def _store(root: Path) -> PredictionStore:
    return PredictionStore(root / "predictions", root / "folds", root / "checkpoints")


def _scrambled(data: CohortData, rids: list[int], what: str) -> CohortData:
    """Copy of ``data`` with the labels, covariates or proteome of ``rids``
    replaced by other values."""
    rng = np.random.default_rng(99)
    labels = data.labels.copy()
    clinical = data.clinical.copy()
    proteome = data.proteome
    if what == "labels":
        labels.loc[rids, "time"] = rng.uniform(30.0, 3000.0, size=len(rids))
        labels.loc[rids, "event"] = ~labels.loc[rids, "event"].to_numpy()
        labels.loc[rids, "censor_time"] = labels.loc[rids, "time"] + 1.0
        labels.loc[rids, "slope"] = rng.normal(size=len(rids))
    elif what == "clinical":
        for column in ("cdrsb", "adas13", "mmse", "faq"):
            clinical.loc[rids, column] = rng.normal(50.0, 20.0, size=len(rids))
    elif what == "proteome":
        assert proteome is not None
        X = proteome.X_log2.copy()
        X.loc[rids] = rng.normal(3.0, 4.0, size=(len(rids), X.shape[1]))
        proteome = FoldInputs(X, proteome.batch, "synthetic-scrambled")
    else:
        raise ValueError(what)
    return CohortData(labels=labels, clinical=clinical, proteome=proteome)


# -----------------------------------------------------------------------------
# Test arms (module level, so that worker processes can import them).
# -----------------------------------------------------------------------------


def _inner_c(fold: InnerFold, alpha: float) -> float:
    model = ClinicalCoxBaseline(alpha).fit(fold.train.clinical, fold.train.y)
    return concordance(fold.val.y, model.predict_risk(fold.val.clinical))


class RidgeArm:
    """The clinical baseline model through the runner: Cox ridge, α by mean inner C."""

    name = "ridge"
    uses_proteomics = False

    def __init__(self, alphas: tuple[float, ...] = _ALPHAS) -> None:
        self.alphas = tuple(alphas)
        self.config = {"alphas": list(self.alphas)}

    def tune(
        self, train: FoldData, inner_folds: Any, rng: np.random.Generator
    ) -> dict[str, Any]:
        means = [
            float(np.mean([_inner_c(f, a) for f in inner_folds])) for a in self.alphas
        ]
        return {"alpha": self.alphas[int(np.argmax(means))], "n_train": train.n}

    def fit(self, train: FoldData, params: Any, seed: int) -> ClinicalCoxBaseline:
        return ClinicalCoxBaseline(float(params["alpha"])).fit(train.clinical, train.y)

    def predict_risk(self, model: ClinicalCoxBaseline, test: FoldData) -> np.ndarray:
        return model.predict_risk(test.clinical)


class SurvivalRidgeArm(RidgeArm):
    """Adds a survival curve and a coefficient artifact to :class:`RidgeArm`."""

    name = "ridge_surv"

    def predict_survival(
        self, model: ClinicalCoxBaseline, test: FoldData, times: list[float]
    ) -> np.ndarray:
        hazard = np.exp(np.clip(model.predict_risk(test.clinical), -5.0, 5.0))
        return np.exp(-np.outer(hazard, np.asarray(times) / 2000.0))

    def artifacts(
        self, model: ClinicalCoxBaseline, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        coef = model._pipeline.named_steps["cox"].coef_  # noqa: SLF001
        return {"coef": pd.DataFrame({"covariate": model.features, "coef": coef})}


def _median_event_time(train: FoldData) -> list[float]:
    """A fold-specific horizon computed from the train fold (like t_k)."""
    assert train.time is not None and train.event is not None
    return [float(np.median(train.time[train.event])) + 0.5]


class SpyArm:
    """Records what the runner hands to each method (serial runs only)."""

    name = "spy"
    uses_proteomics = False
    columns = ("cdrsb", "adas13")

    def __init__(self) -> None:
        self.tune_calls: list[dict[str, Any]] = []
        self.fit_calls: list[dict[str, Any]] = []
        self.predict_calls: list[dict[str, Any]] = []

    @staticmethod
    def _fit(train: FoldData, column: str) -> tuple[str, float, float]:
        x = train.clinical[column].astype(float)
        return column, float(x.mean()), float(x.std())

    @staticmethod
    def _risk(model: tuple[str, float, float], fold: FoldData) -> np.ndarray:
        column, mean, sd = model
        return (fold.clinical[column].astype(float).to_numpy() - mean) / sd

    def tune(
        self, train: FoldData, inner_folds: Any, rng: np.random.Generator
    ) -> dict[str, Any]:
        self.tune_calls.append(
            {
                "key": train.fold_key,
                "train": frozenset(train.rids),
                "inner": [
                    (
                        f.train.fold_key,
                        frozenset(f.train.rids),
                        frozenset(f.val.rids),
                        f.val.has_outcomes,
                    )
                    for f in inner_folds
                ],
            }
        )
        scores = {
            column: float(
                np.mean(
                    [
                        concordance(
                            f.val.y, self._risk(self._fit(f.train, column), f.val)
                        )
                        for f in inner_folds
                    ]
                )
            )
            for column in self.columns
        }
        best = max(self.columns, key=lambda c: scores[c])
        return {"column": best, "draw": int(rng.integers(0, 2**31)), "n": train.n}

    def fit(self, train: FoldData, params: Any, seed: int) -> tuple[str, float, float]:
        self.fit_calls.append(
            {"key": train.fold_key, "rids": frozenset(train.rids), "seed": seed}
        )
        return self._fit(train, str(params["column"]))

    def predict_risk(
        self, model: tuple[str, float, float], test: FoldData
    ) -> np.ndarray:
        self.predict_calls.append(
            {
                "key": test.fold_key,
                "rids": frozenset(test.rids),
                "has_outcomes": test.has_outcomes,
                "role": test.role,
            }
        )
        return self._risk(model, test)


class ProteomeArm:
    """A toy proteomic arm: event-association weights on the top-k proteins."""

    name = "prot"
    uses_proteomics = True
    ks = (5, 15)

    def __init__(self) -> None:
        self.config = {"ks": list(self.ks)}
        self.n_calls = 0
        self.inner_train_abs_mean: list[float] = []
        self.outer_train_abs_mean: list[float] = []

    @staticmethod
    def _weights(train: FoldData, k: int) -> np.ndarray:
        assert train.X is not None and train.event is not None
        X = train.X.to_numpy(dtype=np.float64)
        centered = train.event.astype(float) - train.event.mean()
        score = X.T @ centered / train.n
        weights = np.zeros_like(score)
        top = np.argsort(-np.abs(score), kind="stable")[:k]
        weights[top] = score[top]
        return weights

    @staticmethod
    def _risk(weights: np.ndarray, fold: FoldData) -> np.ndarray:
        assert fold.X is not None
        return fold.X.to_numpy(dtype=np.float64) @ weights

    def tune(
        self, train: FoldData, inner_folds: Any, rng: np.random.Generator
    ) -> dict[str, Any]:
        self.n_calls += 1
        assert train.X is not None
        self.outer_train_abs_mean.append(
            float(np.abs(train.X.to_numpy(np.float64).mean(axis=0)).max())
        )
        scores = []
        for k in self.ks:
            cs = []
            for f in inner_folds:
                self.inner_train_abs_mean.append(
                    float(np.abs(f.train.X.to_numpy(np.float64).mean(axis=0)).max())
                )
                cs.append(
                    concordance(f.val.y, self._risk(self._weights(f.train, k), f.val))
                )
            scores.append(float(np.mean(cs)))
        return {"k": self.ks[int(np.argmax(scores))]}

    def fit(self, train: FoldData, params: Any, seed: int) -> np.ndarray:
        self.n_calls += 1
        return self._weights(train, int(params["k"]))

    def predict_risk(self, model: np.ndarray, test: FoldData) -> np.ndarray:
        return self._risk(model, test)

    def artifacts(self, model: np.ndarray, train: FoldData) -> dict[str, pd.DataFrame]:
        assert train.X is not None
        return {"weights": pd.DataFrame({"protein": train.X.columns, "weight": model})}


_MASK_COLUMNS = {
    "expert_a": "cdrsb",
    "perm_s1": "adas13",
    "perm_s2": "faq",
    "perm_s3": "mmse",
}


class MaskArm:
    """One covariate per mask, seed-dependent noise, groups ``expert``/``perm``."""

    name = "masked"
    uses_proteomics = False

    def __init__(
        self,
        mask_id: str | None = None,
        log: list[tuple[Any, ...]] | None = None,
        fail_flag: Path | None = None,
        noise: float = 0.3,
    ) -> None:
        self.mask_id = mask_id
        self.log = [] if log is None else log
        self.fail_flag = fail_flag
        self.noise = noise
        self.config = {"noise": noise}

    def for_mask(self, mask_id: str) -> MaskArm:
        return MaskArm(mask_id, self.log, self.fail_flag, self.noise)

    def tuning_group(self, mask_id: str) -> str:
        return mask_id.split("_")[0]

    def tune(
        self, train: FoldData, inner_folds: Any, rng: np.random.Generator
    ) -> dict[str, Any]:
        self.log.append(("tune", train.fold_key, self.mask_id))
        return {"scale": float(rng.uniform(1.0, 2.0))}

    def fit(self, train: FoldData, params: Any, seed: int) -> dict[str, Any]:
        assert self.mask_id is not None
        self.log.append(("fit", train.fold_key, self.mask_id, seed))
        if (
            self.fail_flag is not None
            and self.fail_flag.exists()
            and train.fold_key == (1, 1, None)
            and self.mask_id == "perm_s2"
        ):
            raise RuntimeError("simulated crash")
        x = train.clinical[_MASK_COLUMNS[self.mask_id]].astype(float)
        return {
            "column": _MASK_COLUMNS[self.mask_id],
            "mean": float(x.mean()),
            "sd": float(x.std()),
            "scale": float(params["scale"]),
            "seed": seed,
        }

    def predict_risk(self, model: dict[str, Any], test: FoldData) -> np.ndarray:
        x = test.clinical[model["column"]].astype(float).to_numpy()
        risk = model["scale"] * (x - model["mean"]) / model["sd"]
        if model["seed"] >= 0:
            rng = np.random.default_rng([model["seed"], test.n])
            risk = risk + rng.normal(0.0, self.noise, size=test.n)
        return risk


class MutatingArm(RidgeArm):
    """Breaks the contract: rescales a train label array in place."""

    name = "mutating"

    def fit(self, train: FoldData, params: Any, seed: int) -> ClinicalCoxBaseline:
        model = super().fit(train, params, seed)
        assert train.time is not None
        train.time[:] = train.time * 2.0
        return model


# -----------------------------------------------------------------------------
# Core tests of the runner.
# -----------------------------------------------------------------------------


def test_nested_cv_no_leakage(tmp_path: Path) -> None:
    """Tuning sees inner folds only; fits see train only; predictions see no
    label; and nothing fitted for a fold changes when its test fold changes."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    arm = SpyArm()
    run_nested_cv(
        arm,
        splits,
        [1, 2],
        data=data,
        store=_store(tmp_path / "spy"),
        options=_options(),
    )

    folds = {(rep, int(f["outer_fold"])): f for rep in splits for f in splits[rep]}
    assert len(arm.tune_calls) == len(folds)
    for call in arm.tune_calls:
        rep, outer, inner = call["key"]
        fold = folds[(rep, outer)]
        test = set(fold["test_rids"])
        assert inner is None
        assert call["train"] == set(fold["train_rids"])
        assert not call["train"] & test
        assert len(call["inner"]) == len(fold["inner_folds"])
        for j, (key, train_rids, val_rids, val_has_outcomes) in enumerate(
            call["inner"]
        ):
            assert key == (rep, outer, j)
            assert train_rids == set(fold["inner_folds"][j]["train_rids"])
            assert val_rids == set(fold["inner_folds"][j]["val_rids"])
            assert not (train_rids | val_rids) & test, "tuning touched the test fold"
            assert val_has_outcomes, "tuning needs the validation labels"

    for call in arm.fit_calls:
        rep, outer, inner = call["key"]
        fold = folds[(rep, outer)]
        expected = (
            fold["train_rids"]
            if inner is None
            else fold["inner_folds"][inner]["train_rids"]
        )
        assert call["rids"] == set(expected)
        assert not call["rids"] & set(fold["test_rids"])
    for call in arm.predict_calls:
        rep, outer, inner = call["key"]
        fold = folds[(rep, outer)]
        expected = (
            fold["test_rids"]
            if inner is None
            else fold["inner_folds"][inner]["val_rids"]
        )
        assert call["rids"] == set(expected)
        assert call["role"] == "eval"
        assert not call["has_outcomes"], "predict_risk received outcomes"

    # Behaviour: change the test fold of (rep 1, outer 0) and refit that fold.
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for label in ("base", "labels", "clinical"):
        store = _store(tmp_path / label)
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        run_nested_cv(
            RidgeArm(),
            splits,
            [1],
            data=variant,
            store=store,
            options=_options(),
            outer_folds=[0],
        )
        runs[label] = (
            read_predictions(store, "ridge"),
            read_inner_predictions(store, "ridge"),
            read_fold_table(store, "ridge"),
        )
    base_pred, base_inner, base_table = runs["base"]
    # Test labels changed: same hyperparameters, same predictions.
    assert_frame_equal(runs["labels"][0], base_pred)
    assert_frame_equal(runs["labels"][1], base_inner)
    assert runs["labels"][2]["params"].tolist() == base_table["params"].tolist()
    assert not np.allclose(runs["labels"][2]["c_harrell"], base_table["c_harrell"])
    # Test covariates changed: same hyperparameters and inner predictions (all
    # fitted without the test fold); only the test predictions move.
    assert_frame_equal(runs["clinical"][1], base_inner)
    assert runs["clinical"][2]["params"].tolist() == base_table["params"].tolist()
    assert not np.allclose(runs["clinical"][0]["risk"], base_pred["risk"])

    # A FoldData without outcomes cannot build a target.
    blind = FoldData(1, 0, None, "eval", (1,), data.clinical.iloc[:1])
    with pytest.raises(RuntimeError, match="no outcomes"):
        _ = blind.y


def test_nested_cv_no_leakage_proteome(tmp_path: Path) -> None:
    """The proteome of every fold, inner folds included, is preprocessed on
    its own train rows, and the test rows never reach a fitted quantity."""
    data, _, cohort = _cohort(proteome=True)
    splits = _splits(cohort)
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for label in ("base", "proteome"):
        arm = ProteomeArm()
        store = _store(tmp_path / label)
        variant = data if label == "base" else _scrambled(data, test_rids, "proteome")
        run_nested_cv(
            arm,
            splits,
            [1],
            data=variant,
            store=store,
            options=_options(),
            outer_folds=[0],
        )
        # Train matrices are z-scored on themselves: the whole chain was
        # refitted on each inner-train fold, not reused from the outer fold.
        assert len(arm.inner_train_abs_mean) == len(arm.ks) * 2
        assert max(arm.inner_train_abs_mean) < 1e-5
        assert max(arm.outer_train_abs_mean) < 1e-5
        runs[label] = {
            "pred": read_predictions(store, "prot"),
            "inner": read_inner_predictions(store, "prot"),
            "table": read_fold_table(store, "prot"),
            "weights": pd.read_parquet(store.artifact_path("prot", "weights")),
        }
    base, changed = runs["base"], runs["proteome"]
    assert_frame_equal(changed["inner"], base["inner"])
    assert_frame_equal(changed["weights"], base["weights"])
    assert changed["table"]["params"].tolist() == base["table"]["params"].tolist()
    assert not np.allclose(changed["pred"]["risk"], base["pred"]["risk"])
    assert set(base["weights"].columns) == {
        "rep",
        "outer_fold",
        "mask_id",
        "seed",
        "protein",
        "weight",
    }


def test_refit_in_each_repetition(tmp_path: Path) -> None:
    """Hyperparameters are tuned again in every repetition and outer fold."""
    data, covariates, cohort = _cohort()
    splits = _splits(cohort)

    spy = SpyArm()
    run_nested_cv(
        spy,
        splits,
        [1, 2],
        data=data,
        store=_store(tmp_path / "spy"),
        options=_options(),
    )
    keys = [call["key"] for call in spy.tune_calls]
    assert sorted(keys) == [(rep, outer, None) for rep in (1, 2) for outer in range(3)]
    spy_table = read_fold_table(_store(tmp_path / "spy"), "spy")
    draws = [json.loads(p)["draw"] for p in spy_table["params"]]
    assert len(set(draws)) == len(draws), "a tuning generator was reused"

    store = _store(tmp_path / "both")
    run_nested_cv(
        RidgeArm(), splits, [1, 2], data=data, store=store, options=_options()
    )
    table = read_fold_table(store, "ridge")
    X = covariates.set_index("RID")
    y = make_structured_target(cohort["event"], cohort["time_to_event_days"])
    position = {int(r): i for i, r in enumerate(cohort["RID"])}
    for row in table.itertuples(index=False):
        fold = splits[row.rep][row.outer_fold]
        rows = [position[int(r)] for r in fold["train_rids"]]
        expected = select_ridge_alpha(
            X.iloc[rows], y[rows], fold["inner_folds"], _ALPHAS
        ).best_alpha
        assert json.loads(row.params)["alpha"] == expected
        assert json.loads(row.params)["n_train"] == len(fold["train_rids"])

    # Repetition 2 alone gives what it gives next to repetition 1: no state
    # (hyperparameters, models) is carried from one repetition to the next.
    alone = _store(tmp_path / "alone")
    run_nested_cv(RidgeArm(), splits, [2], data=data, store=alone, options=_options())
    both = read_predictions(store, "ridge")
    assert_frame_equal(
        read_predictions(alone, "ridge"),
        both[both["rep"] == 2].reset_index(drop=True),
    )
    assert_frame_equal(
        read_fold_table(alone, "ridge"), table[table["rep"] == 2].reset_index(drop=True)
    )


def test_prediction_store_schema(tmp_path: Path) -> None:
    """Columns, dtypes and coverage of the three store files and the metadata."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    summary = run_nested_cv(
        RidgeArm(), splits, [1, 2], data=data, store=store, options=_options()
    )

    pred = read_predictions(store, "ridge")
    assert list(pred.columns) == [*PREDICTION_KEYS, "risk"]
    assert pred["risk"].dtype == np.float64 and np.isfinite(pred["risk"]).all()
    for column in ("rep", "outer_fold", "RID", "seed"):
        assert pred[column].dtype == np.int64
    assert set(pred["mask_id"]) == {NO_MASK}
    assert set(pred["seed"]) == {SEED_AVERAGE}
    assert len(pred) == 2 * data.n
    # In each repetition every patient gets exactly one test prediction.
    assert (pred.groupby(["rep", "RID"]).size() == 1).all()
    assert pred.groupby("rep")["RID"].nunique().tolist() == [data.n, data.n]
    assert not pred.duplicated(list(PREDICTION_KEYS)).any()

    inner = read_inner_predictions(store, "ridge")
    assert list(inner.columns) == [*INNER_KEYS, "risk"]
    for (rep, outer), group in inner.groupby(["rep", "outer_fold"]):
        train = set(splits[rep][outer]["train_rids"])
        # Each outer-train patient is predicted once, by the inner model that
        # did not see it; the outer test fold never appears.
        assert set(group["RID"]) == train
        assert len(group) == len(train)
        for j, fold in enumerate(splits[rep][outer]["inner_folds"]):
            assert set(group.loc[group["inner_fold"] == j, "RID"]) == set(
                fold["val_rids"]
            )

    table = read_fold_table(store, "ridge")
    assert list(table.columns) == list(FOLD_TABLE_COLUMNS)
    assert "RID" not in table.columns
    assert len(table) == 6
    assert (table["n_train"] + table["n_test"] == data.n).all()
    assert table["n_events"].sum() == 2 * int(data.labels["event"].sum())
    assert table[["c_harrell", "uno_c", "auc_24", "auc_36"]].notna().all().all()
    assert all(isinstance(json.loads(p), dict) for p in table["params"])
    assert b"\r" not in store.fold_table_path("ridge").read_bytes()

    meta = json.loads(store.meta_path("ridge").read_text(encoding="utf-8"))
    assert meta["identity"]["arm"] == "ridge"
    assert meta["identity"]["data_fingerprint"] == data.fingerprint
    assert meta["arm_config"] == {"alphas": list(_ALPHAS)}
    assert meta["files"]["predictions"] == file_sha256(store.predictions_path("ridge"))
    assert meta["files"]["fold_table"] == file_sha256(store.fold_table_path("ridge"))
    assert summary.sha256 == meta["files"]
    # Checkpoints are removed once the store is written.
    assert not (tmp_path / "checkpoints" / "ridge").exists()
    assert "C_w" in format_run_summary(summary)


def test_g0_guard_blocks_proteomic_arms(tmp_path: Path) -> None:
    """A proteomic arm never runs on the real cohort while G0 is closed."""
    data, _, cohort = _cohort(proteome=True)
    splits = _splits(cohort)
    closed = G0Gate(False, "base.yaml: preregistration.g0_passed is not true")
    opened = G0Gate(True, "base.yaml: G0 passed")

    for gate in (closed, None):
        arm = ProteomeArm()
        store = _store(tmp_path / f"blocked_{gate is None}")
        real = replace(data, real=True, gate=gate)
        with pytest.raises(G0NotPassedError, match="Gate G0 is closed"):
            run_nested_cv(arm, splits, [1], data=real, store=store, options=_options())
        assert arm.n_calls == 0, "the arm was called before the gate was checked"
        assert not store.predictions_dir.exists()
        assert not store.fold_tables_dir.exists()

    real_closed = replace(data, real=True, gate=closed)
    # Arms without proteomics are allowed before G0.
    run_nested_cv(
        RidgeArm(),
        splits,
        [1],
        data=real_closed,
        store=_store(tmp_path / "clinical"),
        options=_options(),
    )
    # With the gate open the same arm runs; synthetic data are never blocked.
    for label, variant in (
        ("open", replace(data, real=True, gate=opened)),
        ("syn", data),
    ):
        arm = ProteomeArm()
        run_nested_cv(
            arm,
            splits,
            [1],
            data=variant,
            store=_store(tmp_path / label),
            options=_options(),
        )
        assert arm.n_calls > 0


def test_cw_from_fold_table_matches_predictions(tmp_path: Path) -> None:
    """C_w from the fold table equals C_w from the prediction store."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    masks = ["expert_a", "perm_s1", "perm_s2"]
    summary = run_nested_cv(
        MaskArm(),
        splits,
        [1, 2],
        data=data,
        store=store,
        options=_options(),
        mask_ids=masks,
        seeds=[0, 1, 2],
    )
    table = read_fold_table(store, "masked")
    pred = read_predictions(store, "masked")
    for mask_id in masks:
        rows = table[table["mask_id"] == mask_id]
        averaged = pred[(pred["mask_id"] == mask_id) & (pred["seed"] == SEED_AVERAGE)]
        c_table = cw_from_fold_table(rows)
        c_pred = cw_from_predictions(averaged, data.labels)
        labels = data.labels.loc[averaged["RID"].to_numpy()]
        c_direct = within_fold_concordance(
            labels["time"].to_numpy(),
            labels["event"].to_numpy(),
            averaged["risk"].to_numpy(),
            (averaged["rep"] * 10 + averaged["outer_fold"]).to_numpy(),
        )
        assert c_table == pytest.approx(c_pred, abs=1e-12)
        assert c_table == pytest.approx(c_direct, abs=1e-12)
        weighted = (rows["c_harrell"] * rows["n_comparable"]).sum() / rows[
            "n_comparable"
        ].sum()
        assert c_table == pytest.approx(weighted, abs=1e-12)
        reported = summary.c_w[
            (summary.c_w["mask_id"] == mask_id) & (summary.c_w["rep"] == 0)
        ]
        assert reported["c_w_table"].item() == pytest.approx(c_table, abs=1e-12)
        assert reported["n_folds"].item() == 6
    assert len(summary.c_w) == len(masks) * 3

    # The check is not vacuous: a prediction that no longer matches the fold
    # table is caught.
    tampered = pred.copy()
    tampered.loc[tampered["seed"] == SEED_AVERAGE, "risk"] *= -1.0
    tampered.to_parquet(store.predictions_path("masked"), index=False)
    with pytest.raises(RuntimeError, match="pair counts"):
        verify_store(store, "masked", data.labels)


# -----------------------------------------------------------------------------
# More runner behaviour.
# -----------------------------------------------------------------------------


def test_runner_matches_original_baseline_loop(tmp_path: Path) -> None:
    """The runner reproduces ``run_clinical_baseline_cv`` exactly."""
    data, covariates, cohort = _cohort()
    splits = _splits(cohort, seeds=(0,))
    options = _options(
        eval=EvalSettings(
            uno_tau_days=1461.0,
            auc_days={"auc_24": 24 * _MONTH_DAYS, "auc_36": 36 * _MONTH_DAYS},
        )
    )
    store = _store(tmp_path)
    run_nested_cv(RidgeArm(), splits, [1], data=data, store=store, options=options)
    reference = run_clinical_baseline_cv(
        covariates,
        cohort,
        splits[1],
        alphas=_ALPHAS,
        eval_times_months=(24, 36),
        n_boot=5,
    )
    pred = read_predictions(store, "ridge").set_index("RID")["risk"]
    oof = reference.oof.set_index("RID")["risk"]
    np.testing.assert_allclose(
        pred.loc[oof.index].to_numpy(), oof.to_numpy(), rtol=0, atol=1e-12
    )

    table = read_fold_table(store, "ridge")
    per_fold = reference.table[reference.table["fold"] != "aggregate"]
    np.testing.assert_allclose(
        table["c_harrell"], per_fold["c_index"].astype(float), atol=1e-12
    )
    np.testing.assert_allclose(
        table["auc_24"], per_fold["td_auc_24m"].astype(float), atol=1e-12
    )
    np.testing.assert_allclose(
        table["auc_36"], per_fold["td_auc_36m"].astype(float), atol=1e-12
    )
    assert [json.loads(p)["alpha"] for p in table["params"]] == [
        s.best_alpha for s in reference.alpha_selections
    ]


def test_masks_tuning_groups_and_seed_average(tmp_path: Path) -> None:
    """Masks share tuning by group; the seed mean is taken within one mask."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    arm = MaskArm()
    masks = ["expert_a", "perm_s1", "perm_s2"]
    seeds = [0, 1, 2]
    summary = run_nested_cv(
        arm,
        splits,
        [1],
        data=data,
        store=store,
        options=_options(store_inner=("expert_a",)),
        mask_ids=masks,
        seeds=seeds,
    )
    # One tune per group and outer fold, on the group's first mask.
    tunes = [entry for entry in arm.log if entry[0] == "tune"]
    assert summary.n_tune_calls == len(tunes) == 3 * 2
    assert {entry[2] for entry in tunes} == {"expert_a", "perm_s1"}
    table = read_fold_table(store, "masked")
    for _, group in table.groupby("outer_fold"):
        params = group.set_index("mask_id")["params"]
        assert params["perm_s1"] == params["perm_s2"]
        # Same search stream for every group of a fold: no family is favoured.
        assert params["expert_a"] == params["perm_s1"]

    pred = read_predictions(store, "masked")
    assert set(pred["seed"]) == {SEED_AVERAGE, *seeds}
    assert len(pred) == data.n * len(masks) * (len(seeds) + 1)
    wide = pred.pivot_table(index=["RID", "mask_id"], columns="seed", values="risk")
    np.testing.assert_allclose(
        wide[SEED_AVERAGE], wide[seeds].mean(axis=1), rtol=0, atol=1e-12
    )
    # The mean is within a mask: the three masks keep different seed means.
    by_mask = wide[SEED_AVERAGE].unstack("mask_id")
    assert not np.allclose(by_mask["perm_s1"], by_mask["perm_s2"])

    inner = read_inner_predictions(store, "masked")
    assert set(inner["mask_id"]) == {"expert_a"}
    assert set(inner["seed"]) == {SEED_AVERAGE, *seeds}

    # Masks may differ by repetition (pc1_cox: 999 masks in repetition 1 only).
    run_nested_cv(
        MaskArm(),
        splits,
        [1, 2],
        data=data,
        store=_store(tmp_path / "by_rep"),
        options=_options(store_inner=False),
        mask_ids={1: masks, 2: ["expert_a"]},
        seeds=seeds,
    )
    by_rep = read_fold_table(_store(tmp_path / "by_rep"), "masked")
    assert by_rep.groupby("rep")["mask_id"].nunique().to_dict() == {1: 3, 2: 1}
    assert not _store(tmp_path / "by_rep").inner_path("masked").exists()

    with pytest.raises(ValueError, match="no `for_mask`"):
        run_nested_cv(
            RidgeArm(),
            splits,
            [1],
            data=data,
            store=_store(tmp_path / "bad"),
            options=_options(),
            mask_ids=["expert_a"],
        )


def test_parallel_equals_serial(tmp_path: Path) -> None:
    """Results do not depend on ``n_jobs`` (worker processes, any order)."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    stores = {jobs: _store(tmp_path / f"jobs{jobs}") for jobs in (1, 2)}
    for jobs, store in stores.items():
        run_nested_cv(
            MaskArm(),
            splits,
            [1, 2],
            data=data,
            store=store,
            options=_options(),
            mask_ids=["expert_a", "perm_s1"],
            seeds=[0, 1],
            n_jobs=jobs,
        )
    assert_frame_equal(
        read_predictions(stores[2], "masked"), read_predictions(stores[1], "masked")
    )
    assert_frame_equal(
        read_inner_predictions(stores[2], "masked"),
        read_inner_predictions(stores[1], "masked"),
    )
    assert (
        stores[2].fold_table_path("masked").read_bytes()
        == stores[1].fold_table_path("masked").read_bytes()
    )


def test_resume_reuses_finished_masks(tmp_path: Path) -> None:
    """An interrupted run resumes from its checkpoints and ends identical."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    masks = ["expert_a", "perm_s1", "perm_s2", "perm_s3"]
    kwargs: dict[str, Any] = {
        "data": data,
        "options": _options(),
        "mask_ids": masks,
        "seeds": [0, 1],
    }
    reference = _store(tmp_path / "reference")
    run_nested_cv(MaskArm(), splits, [1], store=reference, **kwargs)

    store = _store(tmp_path / "interrupted")
    flag = tmp_path / "fail"
    flag.touch()
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_nested_cv(MaskArm(fail_flag=flag), splits, [1], store=store, **kwargs)
    assert not store.predictions_path("masked").exists()
    done = sorted(
        p.name for p in (tmp_path / "interrupted/checkpoints/masked").rglob("mask__*")
    )
    assert len(done) == 4 + 2  # outer fold 0 whole, outer fold 1 up to the crash

    flag.unlink()
    arm = MaskArm(fail_flag=flag)
    summary = run_nested_cv(arm, splits, [1], store=store, resume=True, **kwargs)
    assert summary.n_resumed == 6
    refitted = {(entry[1], entry[2]) for entry in arm.log if entry[0] == "fit"}
    assert not {((1, 0, None), m) for m in masks} & refitted
    assert ((1, 1, None), "perm_s1") not in refitted
    assert ((1, 1, None), "perm_s2") in refitted
    # The tuning of the interrupted fold is read back, not repeated.
    assert [e[1] for e in arm.log if e[0] == "tune"] == [(1, 2, None), (1, 2, None)]
    assert_frame_equal(
        read_predictions(store, "masked"), read_predictions(reference, "masked")
    )
    assert_frame_equal(
        read_inner_predictions(store, "masked"),
        read_inner_predictions(reference, "masked"),
    )
    assert (
        store.fold_table_path("masked").read_bytes()
        == reference.fold_table_path("masked").read_bytes()
    )
    assert not (tmp_path / "interrupted/checkpoints/masked").exists()

    # A checkpoint of another configuration is never reused.
    other = _store(tmp_path / "other")
    flag.touch()
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_nested_cv(MaskArm(fail_flag=flag), splits, [1], store=other, **kwargs)
    flag.unlink()
    changed = run_nested_cv(
        MaskArm(noise=0.5), splits, [1], store=other, resume=True, **kwargs
    )
    assert changed.n_resumed == 0

    with pytest.raises(ValueError, match="declare `config`"):
        run_nested_cv(
            SpyArm(),
            splits,
            [1],
            data=data,
            store=other,
            options=_options(),
            resume=True,
        )


def test_store_merge_and_replace(tmp_path: Path) -> None:
    """Calls with the same configuration merge; another configuration is
    refused unless the store is replaced."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    kwargs: dict[str, Any] = {"data": data, "store": store, "options": _options()}

    run_nested_cv(RidgeArm(), splits, [1], **kwargs)
    first = read_predictions(store, "ridge")
    run_nested_cv(RidgeArm(), splits, [2], **kwargs)
    both = read_predictions(store, "ridge")
    assert sorted(both["rep"].unique()) == [1, 2]
    assert_frame_equal(both[both["rep"] == 1].reset_index(drop=True), first)
    assert len(read_fold_table(store, "ridge")) == 6
    assert sorted(read_inner_predictions(store, "ridge")["rep"].unique()) == [1, 2]

    # Recomputing a fold replaces its rows instead of duplicating them.
    sha = file_sha256(store.predictions_path("ridge"))
    run_nested_cv(RidgeArm(), splits, [1], outer_folds=[2], **kwargs)
    assert_frame_equal(read_predictions(store, "ridge"), both)
    assert file_sha256(store.predictions_path("ridge")) == sha

    with pytest.raises(ValueError, match="arm_config_sha256"):
        run_nested_cv(RidgeArm(alphas=(1.0, 5.0)), splits, [2], **kwargs)
    other_data, _, _ = _cohort(seed=3)
    with pytest.raises(ValueError, match="data_fingerprint"):
        run_nested_cv(
            RidgeArm(), splits, [2], data=other_data, store=store, options=_options()
        )
    with pytest.raises(ValueError, match="uno_tau_days"):
        run_nested_cv(
            RidgeArm(),
            splits,
            [2],
            data=data,
            store=store,
            options=_options(
                eval=EvalSettings(1000.0, {"auc_24": 730.0, "auc_36": 1095.0})
            ),
        )
    assert_frame_equal(read_predictions(store, "ridge"), both)

    run_nested_cv(RidgeArm(alphas=(1.0, 5.0)), splits, [2], mode="replace", **kwargs)
    replaced = read_predictions(store, "ridge")
    assert sorted(replaced["rep"].unique()) == [2]
    assert sorted(read_inner_predictions(store, "ridge")["rep"].unique()) == [2]
    assert len(read_fold_table(store, "ridge")) == 3

    # A sensitivity writes next to the main store, under another name.
    run_nested_cv(RidgeArm(), splits, [1], store_name="ridge__variant", **kwargs)
    assert store.predictions_path("ridge__variant").exists()
    assert_frame_equal(read_predictions(store, "ridge"), replaced)


def test_arm_must_not_modify_fold_data(tmp_path: Path) -> None:
    """Fold data are shared across masks and seeds: in-place edits are caught."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    with pytest.raises(RuntimeError, match="modified .* FoldData"):
        run_nested_cv(
            MutatingArm(), splits, [1], data=data, store=store, options=_options()
        )
    assert not store.predictions_path("mutating").exists()
    assert not (tmp_path / "checkpoints" / "mutating" / "rep1_outer0").exists()


def test_survival_columns_and_artifacts(tmp_path: Path) -> None:
    """``surv_<days>`` columns at fixed and train-derived horizons; artifacts."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    run_nested_cv(
        SurvivalRidgeArm(),
        splits,
        [1],
        data=data,
        store=store,
        options=_options(
            survival_times=(730.0, 1095.0), survival_times_fn=_median_event_time
        ),
    )
    pred = read_predictions(store, "ridge_surv")
    surv = [c for c in pred.columns if c.startswith("surv_")]
    assert surv[:2] == ["surv_730", "surv_1095"] or {"surv_730", "surv_1095"} <= set(
        surv
    )
    assert [surv_days(c) for c in surv] == sorted(surv_days(c) for c in surv)
    assert pred[["surv_730", "surv_1095"]].notna().all().all()
    assert (pred["surv_1095"] <= pred["surv_730"]).all()
    values = pred[surv].to_numpy()
    assert np.nanmin(values) >= 0.0 and np.nanmax(values) <= 1.0
    # The train-derived horizon is specific to each fold: its column is filled
    # for that fold only.
    fold_specific = [c for c in surv if c not in ("surv_730", "surv_1095")]
    assert 1 <= len(fold_specific) <= 3
    for column in fold_specific:
        filled = pred.loc[pred[column].notna(), "outer_fold"].unique()
        assert len(filled) >= 1
        train = data.labels.loc[splits[1][int(filled[0])]["train_rids"]]
        expected = float(np.median(train.loc[train["event"], "time"])) + 0.5
        assert surv_days(column) == pytest.approx(expected)
    assert surv_column(730.0) == "surv_730" and surv_column(704.5) == "surv_704.5"
    with pytest.raises(ValueError):
        surv_column(0.0)

    coef = pd.read_parquet(store.artifact_path("ridge_surv", "coef"))
    assert list(coef.columns) == [
        "rep",
        "outer_fold",
        "mask_id",
        "seed",
        "covariate",
        "coef",
    ]
    assert len(coef) == 3 * 9
    assert set(coef["seed"]) == {SEED_AVERAGE}


def test_run_nested_cv_rejects_bad_arguments(tmp_path: Path) -> None:
    """Inconsistent calls stop before anything is computed."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    kwargs: dict[str, Any] = {
        "data": data,
        "store": _store(tmp_path),
        "options": _options(),
    }
    with pytest.raises(ValueError, match="not in splits_by_rep"):
        run_nested_cv(RidgeArm(), splits, [3], **kwargs)
    with pytest.raises(ValueError, match="non-negative"):
        run_nested_cv(RidgeArm(), splits, [1], seeds=[-1], **kwargs)
    with pytest.raises(TypeError, match="Arm protocol"):
        run_nested_cv(object(), splits, [1], **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uses the proteome"):
        run_nested_cv(ProteomeArm(), splits, [1], **kwargs)

    leaky = {1: [dict(fold) for fold in splits[1]]}
    leaky[1][0]["inner_folds"] = [
        {
            "train_rids": list(leaky[1][0]["train_rids"]),
            "val_rids": list(leaky[1][0]["test_rids"]),
        }
    ]
    with pytest.raises(ValueError, match="never the test"):
        run_nested_cv(RidgeArm(), leaky, [1], **kwargs)
    overlapping = {1: [dict(fold) for fold in splits[1]]}
    overlapping[1][0]["train_rids"] = list(overlapping[1][0]["train_rids"]) + list(
        overlapping[1][0]["test_rids"][:2]
    )
    with pytest.raises(ValueError, match="2 patients are in both"):
        run_nested_cv(RidgeArm(), overlapping, [1], **kwargs)
    assert isinstance(RidgeArm(), Arm) and not isinstance(object(), Arm)
    assert not _store(tmp_path).predictions_dir.exists()


def test_score_fold_matches_metrics() -> None:
    """The fold-table metrics are those of ``tfm.evaluation.metrics``."""
    _, _, cohort = _cohort()
    y = make_structured_target(cohort["event"], cohort["time_to_event_days"])
    rng = np.random.default_rng(1)
    risk = rng.normal(size=len(y)) - y["time"] / 2000.0
    y_train, y_test, risk_test = y[:100], y[100:], risk[100:]
    settings = EvalSettings(1461.0, {"auc_24": 730.0, "auc_36": 1095.0})
    scores = score_fold(y_train, y_test, risk_test, settings)
    assert scores["n_test"] == 50
    assert scores["n_events"] == int(y_test["event"].sum())
    assert scores["c_harrell"] == pytest.approx(
        concordance(y_test, risk_test), abs=1e-12
    )
    assert scores["c_harrell"] == scores["n_concordant"] / scores["n_comparable"]
    assert scores["uno_c"] == pytest.approx(uno_c(y_train, y_test, risk_test, 1461.0))
    aucs = time_dependent_auc(y_train, y_test, risk_test, [730.0, 1095.0])
    assert scores["auc_24"] == pytest.approx(aucs[0]) and scores[
        "auc_36"
    ] == pytest.approx(aucs[1])

    # Not estimable -> NaN, never an exception: τ beyond the train follow-up,
    # and a fold without events.
    short = make_structured_target([1, 1, 0, 1], [100.0, 200.0, 300.0, 400.0])
    late = make_structured_target([1, 0, 1, 0], [350.0, 500.0, 900.0, 1200.0])
    out = score_fold(short, late, np.array([4.0, 3.0, 2.0, 1.0]), settings)
    assert np.isnan(out["uno_c"]) and np.isnan(out["auc_24"])
    assert out["c_harrell"] == 1.0
    no_events = make_structured_target([0, 0, 0], [100.0, 200.0, 300.0])
    out = score_fold(y_train, no_events, np.array([1.0, 2.0, 3.0]), settings)
    assert np.isnan(out["c_harrell"]) and out["n_comparable"] == 0


# -----------------------------------------------------------------------------
# Gate G0 and the project configuration.
# -----------------------------------------------------------------------------


def _write_base(path: Path, block: str) -> Path:
    path.write_text(f"seed: 42\n{block}", encoding="utf-8")
    return path


def test_read_g0_gate(tmp_path: Path) -> None:
    """Only the boolean ``g0_passed: true`` opens the gate."""
    block = "preregistration:\n  g0_passed: {passed}\n"
    cases = [
        (block.format(passed="false"), False),
        (block.format(passed="null"), False),
        (block.format(passed="'true'"), False),
        (block.format(passed="1"), False),
        ("preregistration:\n  other: 1\n", False),
        ("preregistration: 1\n", False),
        ("other: 1\n", False),
        (block.format(passed="true"), True),
    ]
    for k, (text, expected) in enumerate(cases):
        gate = read_g0_gate(_write_base(tmp_path / f"base{k}.yaml", text))
        assert gate.open is expected, text
        assert gate.reason
    assert not read_g0_gate(tmp_path / "missing.yaml").open

    # The project's own file parses, and agrees with its composed config.
    project_gate = read_g0_gate(project_root() / "configs" / "base.yaml")
    assert isinstance(project_gate.open, bool)
    assert g0_gate(_compose("train_baselines")).open is project_gate.open


def test_g0_gate_cannot_be_opened_by_override(tmp_path: Path) -> None:
    """The versioned file is the authority; a composed config can only close."""
    closed = _write_base(
        tmp_path / "closed.yaml",
        "preregistration:\n  g0_passed: false\n",
    )
    opened = _write_base(
        tmp_path / "open.yaml",
        "preregistration:\n  g0_passed: true\n",
    )
    cfg = _compose("train_baselines")
    cfg_open = cfg.copy()
    cfg_open.preregistration.g0_passed = True
    cfg_closed = cfg.copy()
    cfg_closed.preregistration.g0_passed = False

    overridden = g0_gate(cfg_open, base_yaml=closed)
    assert not overridden.open and "override" in overridden.reason
    assert g0_gate(cfg_open, base_yaml=opened).open
    assert not g0_gate(cfg_closed, base_yaml=opened).open
    assert not g0_gate(cfg_closed, base_yaml=closed).open


def test_load_cohort_data_respects_gate(tmp_path: Path) -> None:
    """The loader reads the proteome next to the outcomes only after G0, and
    checks the gate before opening the proteome file."""
    data, covariates, cohort = _cohort(n=60, proteome=True)
    assert data.proteome is not None
    rids = cohort["RID"].to_numpy()
    time = cohort["time_to_event_days"].to_numpy()
    event = cohort["event"].to_numpy().astype(bool)
    paths = {
        key: tmp_path / f"{key}.parquet"
        for key in (
            "cohort_parquet",
            "covariates_parquet",
            "converter_followup_parquet",
            "decline_slopes_parquet",
            "somascan_log2_parquet",
            "batch_metadata_parquet",
        )
    }
    cohort.to_parquet(paths["cohort_parquet"])
    covariates.to_parquet(paths["covariates_parquet"])
    followup = pd.DataFrame(
        {
            "RID": rids,
            "c_last_visit_days": time + 100.0 * event,
            "c_phase_end_days": time + 500.0 * event,
            "c_data_end_days": time + 900.0 * event,
        }
    )
    followup.to_parquet(paths["converter_followup_parquet"])
    pd.DataFrame(
        {
            "RID": rids,
            "measure": "cdrsb",
            "window_years": 4.0,
            "slope": np.linspace(-0.2, 1.0, len(rids)),
            "valid": np.arange(len(rids)) >= 5,
            "in_main_cohort": True,
        }
    ).to_parquet(paths["decline_slopes_parquet"])
    data.proteome.X_log2.to_parquet(paths["somascan_log2_parquet"])
    data.proteome.batch.to_frame("plate_id").to_parquet(paths["batch_metadata_parquet"])

    block = "preregistration:\n  g0_passed: {passed}\n"
    closed = _write_base(tmp_path / "closed.yaml", block.format(passed="false"))
    opened = _write_base(tmp_path / "open.yaml", block.format(passed="true"))

    def cfg(passed: bool, **outputs: str) -> DictConfig:
        resolved = {key: str(path) for key, path in paths.items()} | outputs
        return OmegaConf.create(
            {
                "seed": 42,
                "nested_cv": {"converter_censoring": "data_end"},
                "preregistration": {"g0_passed": passed},
                "data": {"outputs": resolved},
            }
        )

    # Gate closed: clinical data load; the proteome file is not even opened.
    missing = str(tmp_path / "does_not_exist.parquet")
    loaded = load_cohort_data(cfg(False), with_proteomics=False, base_yaml=closed)
    assert loaded.real and loaded.proteome is None and not loaded.gate.open
    assert loaded.n == 60 and int(loaded.labels["slope"].notna().sum()) == 55
    np.testing.assert_allclose(
        loaded.labels["censor_time"],
        loaded.labels["time"] + 900.0 * loaded.labels["event"],
    )
    with pytest.raises(G0NotPassedError):
        load_cohort_data(
            cfg(False, somascan_log2_parquet=missing),
            with_proteomics=True,
            base_yaml=closed,
        )
    # A composed config cannot open what the versioned file keeps closed.
    with pytest.raises(G0NotPassedError, match="override"):
        load_cohort_data(cfg(True), with_proteomics=True, base_yaml=closed)

    # Gate open: the proteome is loaded and a proteomic arm may run.
    full = load_cohort_data(cfg(True), with_proteomics=True, base_yaml=opened)
    assert full.gate.open and full.proteome is not None
    assert full.proteome.X_log2.shape == data.proteome.X_log2.shape
    arm = ProteomeArm()
    run_nested_cv(
        arm,
        {1: _make_splits(cohort, n_outer=3, n_inner=2, seed=0)},
        [1],
        data=full,
        store=_store(tmp_path / "store"),
        options=_options(),
        outer_folds=[0],
    )
    assert arm.n_calls > 0
    other_rule = load_cohort_data(
        cfg(True), with_proteomics=False, censoring_rule="last_visit", base_yaml=opened
    )
    assert other_rule.fingerprint != loaded.fingerprint
    with pytest.raises(ValueError, match="Unknown censoring rule"):
        load_cohort_data(cfg(True), with_proteomics=False, censoring_rule="x")

    # Inconsistent follow-up (a converter censored before its event) stops.
    broken = followup.copy()
    broken.loc[np.flatnonzero(event)[:3], "c_data_end_days"] = 1.0
    broken.to_parquet(paths["converter_followup_parquet"])
    with pytest.raises(ValueError, match="3 patients with C_i < T_i"):
        load_cohort_data(cfg(False), with_proteomics=False, base_yaml=closed)


def _compose(config_name: str) -> DictConfig:
    """Compose a project config, priming ``${hydra:runtime.cwd}``."""
    config_dir = project_root() / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    return cfg


def test_project_config_has_runner_settings() -> None:
    """``configs/base.yaml`` and ``configs/data/adni.yaml`` feed the runner."""
    cfg = _compose("train_baselines")
    options = runner_options_from_config(cfg)
    assert options.base_seed == int(cfg.seed)
    assert options.eval.uno_tau_days > 0
    assert options.eval.auc_days == {"auc_24": 730.0, "auc_36": 1095.0}
    times = list(options.survival_times)
    assert times == sorted(set(times)) and {730.0, 1095.0} <= set(times)
    assert all(float(t).is_integer() for t in times)
    assert options.store_inner is True
    assert options.fold_cache_root is not None
    assert options.fold_cache_root.name == "folds"
    assert options.threads_per_worker >= 1 and int(cfg.nested_cv.n_jobs) >= 1
    assert str(cfg.nested_cv.converter_censoring) in CENSOR_COLUMNS
    assert runner_options_from_config(cfg, remove_pc1=True).remove_pc1

    store = store_from_config(cfg)
    assert store.predictions_dir.parts[-3:] == ("data", "processed", "predictions")
    assert store.fold_tables_dir.parts[-3:] == ("reports", "tables", "folds")
    assert store.checkpoint_root is not None
    assert "interim" in store.checkpoint_root.parts
    assert store.inner_path("x").parts[-2:] == ("inner", "x.parquet")
    assert store.artifact_path("x", "coef").name == "x__coef.parquet"


# -----------------------------------------------------------------------------
# Real cohort (skipped without the data; counts and aggregates only).
# -----------------------------------------------------------------------------

_REAL_INPUTS = (
    _ROOT / "data" / "interim" / "cohort.parquet",
    _ROOT / "data" / "interim" / "covariates_baseline.parquet",
    _ROOT / "data" / "interim" / "converter_followup.parquet",
    _ROOT / "data" / "interim" / "decline_slopes.parquet",
    _ROOT / "data" / "processed" / "cv_splits.pkl",
    _ROOT / "data" / "processed" / "cv_splits_rep5.pkl",
)
_BASELINE_TABLE = _ROOT / "reports" / "tables" / "baseline_clinical.csv"
_BASELINE_ALPHAS = (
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


def _real_cfg() -> DictConfig:
    if not all(path.exists() for path in _REAL_INPUTS):
        pytest.skip("Real cohort, outcomes or split files not present.")
    return _compose("train_baselines")


def test_real_cohort_data_loads() -> None:
    """The loader's counts match the cohort, and it respects the gate."""
    cfg = _real_cfg()
    data = load_cohort_data(cfg, with_proteomics=False)
    assert data.real and data.proteome is None and data.gate is not None
    assert data.n == 339
    assert int(data.labels["event"].sum()) == 170
    assert int(data.labels["slope"].notna().sum()) == 336
    converters = data.labels[data.labels["event"]]
    censored = data.labels[~data.labels["event"]]
    assert (converters["censor_time"] >= converters["time"]).all()
    assert (censored["censor_time"] == censored["time"]).all()
    assert "abeta42" in data.clinical.columns
    last_visit = load_cohort_data(
        cfg, with_proteomics=False, censoring_rule="last_visit"
    )
    assert (last_visit.labels["censor_time"] <= data.labels["censor_time"]).all()
    assert last_visit.fingerprint != data.fingerprint

    if not data.gate.open:
        with pytest.raises(G0NotPassedError, match="before Gate G0"):
            load_cohort_data(cfg, with_proteomics=True)


def test_real_clinical_arm_reproduces_original_baseline_folds(tmp_path: Path) -> None:
    """On the real cohort (no proteomics) the runner gives the per-fold C of
    the clinical baseline loop, and its two C_w agree on repetition 1."""
    cfg = _real_cfg()
    if not _BASELINE_TABLE.exists():
        pytest.skip("reports/tables/baseline_clinical.csv not present.")
    data = load_cohort_data(cfg, with_proteomics=False)
    splits = load_repeated_splits(cfg)
    store = _store(tmp_path)
    options = replace(runner_options_from_config(cfg), fold_cache_root=None)
    summary = run_nested_cv(
        RidgeArm(alphas=_BASELINE_ALPHAS),
        splits,
        [1],
        data=data,
        store=store,
        options=options,
        store_name="clinical_check",
    )
    table = read_fold_table(store, "clinical_check")
    original = pd.read_csv(_BASELINE_TABLE)
    per_fold = original[original["fold"].astype(str) != "aggregate"]
    np.testing.assert_allclose(
        table["c_harrell"], per_fold["c_index"].astype(float), rtol=0, atol=1e-9
    )
    assert [json.loads(p)["alpha"] for p in table["params"]] == per_fold[
        "best_alpha"
    ].astype(float).tolist()
    assert table[["uno_c", "auc_24", "auc_36"]].notna().all().all()
    assert table["n_test"].tolist() == [68, 68, 68, 68, 67]
    c_w = summary.c_w[summary.c_w["rep"] == 1]
    assert c_w["c_w_table"].item() == pytest.approx(
        c_w["c_w_predictions"].item(), abs=1e-12
    )
    assert 0.7 < c_w["c_w_table"].item() < 0.9
