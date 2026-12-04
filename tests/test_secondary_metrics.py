"""Tests of the secondary metrics and calibration.

The functions of :mod:`tfm.evaluation.secondary_metrics` and the two helpers
added to :mod:`tfm.evaluation.metrics` against the existing metric functions, and
``scripts/08c_secondary_metrics.py`` on synthetic stores (never real data):
it refuses to run with Gate G0 closed, checks the stores before computing,
uses 1 − Ŝ(t) for the time-dependent AUC, and writes only aggregates. The
last test reads the table of the real run and skips without it.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zlib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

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
from tfm.evaluation.secondary_metrics import (
    MetricSettings,
    admissible_horizons,
    calibration_by_rep,
    common_grid,
    fold_metrics,
    mean_over_masks,
    summarize_folds,
)
from tfm.training.nested_cv import (
    FOLD_TABLE_COLUMNS,
    EvalSettings,
    G0NotPassedError,
    make_cohort_data,
    score_fold,
    surv_column,
)

ROOT = Path(__file__).resolve().parents[1]
QUARTERLY = [
    91.0, 183.0, 274.0, 365.0, 457.0, 548.0, 639.0, 730.0,
    822.0, 913.0, 1004.0, 1095.0, 1187.0, 1278.0, 1370.0, 1461.0,
]  # fmt: skip
SETTINGS = MetricSettings(
    uno_tau_days=1461.0,
    horizons=(730.0, 1095.0),
    calibration_days=1095.0,
    bridge_days=1095.0,
    n_bins=5,
)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "secondary_metrics_script", ROOT / "scripts" / "08c_secondary_metrics.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered first: the script defines a dataclass, which looks its module up.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cohort(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(signal, time, event)`` of a synthetic cohort (days)."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    event_time = rng.exponential(1200.0 * np.exp(-0.8 * signal)) + 60.0
    censor = rng.uniform(400.0, 3200.0, size=n)
    time = np.round(np.minimum(event_time, censor))
    event = event_time <= censor
    return signal, time, event


def _cox_surv(risk: np.ndarray, times: list[float]) -> pd.DataFrame:
    """Ŝ(t | x) = exp(−t/1500 · e^risk) at ``times``."""
    return pd.DataFrame(
        {surv_column(t): np.exp(-t / 1500.0 * np.exp(risk)) for t in times}
    )


# -----------------------------------------------------------------------------
# The two helpers of tfm.evaluation.metrics.
# -----------------------------------------------------------------------------


def test_conversion_auc_matches_sklearn_and_excludes_early_censored() -> None:
    _, time, event = _cohort(200, 1)
    score = np.random.default_rng(2).normal(size=200) - 0.001 * time
    auc, n_used, n_cases = conversion_auc(time, event, score, 1095.0)
    cases = event & (time <= 1095)
    controls = time > 1095
    keep = cases | controls
    assert n_cases == int(cases.sum()) and n_used == int(keep.sum())
    assert n_used < 200  # some censored before 1,095 days are left out
    assert auc == pytest.approx(roc_auc_score(cases[keep], score[keep]), abs=1e-15)
    # A censored patient at or before the horizon never counts; one after it
    # is a control whatever its status.
    flipped = time.copy()
    flipped[(~event) & (time <= 1095)] = 1095.0
    assert conversion_auc(flipped, event, score, 1095.0)[1] == n_used
    with pytest.raises(ValueError, match="cases and controls"):
        conversion_auc(time, np.zeros(200, bool), score, 1095.0)


def test_censor_beyond_leaves_every_brier_below_it_unchanged() -> None:
    _, time, event = _cohort(300, 3)
    y_train = make_structured_target(event[:200], time[:200])
    y_test = make_structured_target(event[200:], time[200:])
    limit = 2000.0
    capped, n_changed = censor_beyond(y_test, limit)
    assert n_changed == int((time[200:] > limit).sum()) > 0
    assert capped["time"].max() == limit
    assert not capped["event"][time[200:] > limit].any()
    rng = np.random.default_rng(4)
    surv = rng.uniform(0.2, 0.95, size=(100, 4))
    grid = [365.0, 730.0, 1095.0, 1461.0]
    for j, t in enumerate(grid):
        assert brier_ipcw(y_train, capped, surv[:, j], t) == pytest.approx(
            brier_ipcw(y_train, y_test, surv[:, j], t), abs=1e-15
        )
    assert integrated_brier(y_train, capped, surv, grid) == pytest.approx(
        integrated_brier(y_train, y_test, surv, grid), abs=1e-15
    )
    same, none_changed = censor_beyond(y_test, float(time.max()) + 1.0)
    assert none_changed == 0 and np.array_equal(same, y_test)


# -----------------------------------------------------------------------------
# Fold metrics.
# -----------------------------------------------------------------------------


def _fold(seed: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    signal, time, event = _cohort(260, seed)
    y_train = make_structured_target(event[:200], time[:200])
    y_test = make_structured_target(event[200:], time[200:])
    risk = signal[200:] + np.random.default_rng(seed).normal(scale=0.5, size=60)
    return y_train, y_test, risk, signal[200:]


def test_fold_metrics_match_the_toolkit() -> None:
    y_train, y_test, risk, _ = _fold()
    grid = admissible_horizons(QUARTERLY, y_train, y_test)
    surv = _cox_surv(risk, QUARTERLY)
    out = fold_metrics(y_train, y_test, risk, surv, SETTINGS, grid=grid)
    assert set(SETTINGS.metric_columns()) <= set(out)
    assert out["uno_c"] == uno_c(y_train, y_test, risk, 1461.0)
    for t in (730.0, 1095.0):
        s = surv[surv_column(t)].to_numpy()
        label = str(int(t))
        assert out[f"auc_{label}"] == time_dependent_auc(y_train, y_test, 1 - s, [t])[0]
        assert out[f"auc_{label}_risk"] == pytest.approx(
            time_dependent_auc(y_train, y_test, risk, [t])[0], abs=1e-15
        )
        assert out[f"brier_{label}"] == brier_ipcw(y_train, y_test, s, t)
    matrix = surv[[surv_column(t) for t in grid]].to_numpy()
    assert out["ibs_grid"] == integrated_brier(y_train, y_test, matrix, grid)
    assert np.isnan(out["ibs_boundaries"])
    s3 = surv[surv_column(1095.0)].to_numpy()
    auc, n_used, n_cases = conversion_auc(y_test["time"], y_test["event"], 1 - s3, 1095)
    assert (out["bridge_auc"], out["bridge_n"], out["bridge_cases"]) == (
        auc,
        n_used,
        n_cases,
    )
    attrs = calibration_at(1095.0, s3, y_test, n_bins=5).attrs
    assert out["cal_slope_fold"] == attrs["slope"]
    assert out["cal_intercept_fold"] == attrs["intercept"]
    # A single Cox fit: 1 − Ŝ(t) orders patients as the risk does.
    assert out["auc_730"] == pytest.approx(out["auc_730_risk"], abs=1e-12)


def test_interval_arms_use_one_minus_survival_at_t() -> None:
    y_train, y_test, risk, signal = _fold(6)
    rng = np.random.default_rng(7)
    boundaries = (360.0, 700.0, 800.0, 1470.0)
    surv = pd.DataFrame(
        {
            # Survival that does not follow the summary risk's order.
            surv_column(t): np.clip(
                np.exp(-t / 1500.0 * np.exp(0.3 * signal + rng.normal(size=60))),
                0,
                1,
            )
            for t in (*boundaries, 730.0, 1095.0)
        }
    )
    out = fold_metrics(y_train, y_test, risk, surv, SETTINGS, boundaries=boundaries)
    for t in (730.0, 1095.0):
        s = surv[surv_column(t)].to_numpy()
        label = str(int(t))
        by_surv = time_dependent_auc(y_train, y_test, 1 - s, [t])[0]
        by_risk = time_dependent_auc(y_train, y_test, risk, [t])[0]
        assert out[f"auc_{label}"] == by_surv
        assert out[f"auc_{label}_risk"] == pytest.approx(by_risk, abs=1e-15)
        assert abs(by_surv - by_risk) > 1e-3
    matrix = surv[[surv_column(t) for t in boundaries]].to_numpy()
    assert out["ibs_boundaries"] == integrated_brier(
        y_train, y_test, matrix, boundaries
    )
    assert np.isnan(out["ibs_grid"])


def test_fold_metrics_censor_test_follow_up_beyond_train() -> None:
    y_train, y_test, risk, _ = _fold(8)
    # scikit-survival refuses to extend Ĝ only when the last train time is an
    # event (Ĝ is then still positive there), as in five real folds.
    y_train["event"][np.argmax(y_train["time"])] = True
    train_max = float(y_train["time"].max())
    longer = y_test.copy()
    longer["time"][0] = train_max + 500.0
    surv = _cox_surv(risk, QUARTERLY)
    with pytest.raises(ValueError):
        brier_ipcw(y_train, longer, surv[surv_column(730.0)].to_numpy(), 730.0)
    out = fold_metrics(y_train, longer, risk, surv, SETTINGS)
    assert out["brier_censored"] == 1.0 and np.isfinite(out["brier_730"])
    capped, _ = censor_beyond(longer, train_max)
    assert out["brier_730"] == brier_ipcw(
        y_train, capped, surv[surv_column(730.0)].to_numpy(), 730.0
    )


def test_fold_metrics_refuse_bad_inputs() -> None:
    y_train, y_test, risk, _ = _fold(9)
    surv = _cox_surv(risk, QUARTERLY)
    with pytest.raises(ValueError, match="risk"):
        fold_metrics(y_train, y_test, risk[:-1], surv, SETTINGS)
    with pytest.raises(ValueError, match="Missing survival"):
        fold_metrics(y_train, y_test, risk, surv.drop(columns="surv_730"), SETTINGS)
    bad = surv.copy()
    bad.loc[0, "surv_1095"] = 1.5
    with pytest.raises(ValueError, match="inside"):
        fold_metrics(y_train, y_test, risk, bad, SETTINGS)
    with pytest.raises(ValueError, match="one of the horizons"):
        MetricSettings(1461.0, (730.0,), 1095.0, 730.0)


def test_grids_keep_only_admissible_horizons() -> None:
    y_train = make_structured_target([1, 0, 1, 0], [100.0, 500.0, 900.0, 2000.0])
    y_test = make_structured_target([1, 0, 1], [200.0, 800.0, 1500.0])
    assert admissible_horizons([100, 200, 730, 1461, 1600], y_train, y_test) == (
        200.0,
        730.0,
        1461.0,
    )
    other = make_structured_target([1, 1], [300.0, 1000.0])
    assert common_grid(
        [200, 365, 730, 1461], [(y_train, y_test), (y_train, other)]
    ) == (
        365.0,
        730.0,
    )
    with pytest.raises(ValueError, match="two"):
        common_grid([200, 1461], [(y_train, y_test), (y_train, other)])


def test_mean_over_masks_and_fold_summary() -> None:
    rows = pd.DataFrame(
        {
            "rep": [1, 1, 1, 1],
            "outer_fold": [0, 0, 1, 1],
            "mask_id": ["a", "b", "a", "b"],
            "x": [0.6, 0.8, 0.5, np.nan],
        }
    )
    means = mean_over_masks(rows, ["x"])
    assert means["n_masks"].tolist() == [2, 2]
    assert means["x"].iloc[0] == pytest.approx(0.7) and np.isnan(means["x"].iloc[1])
    with pytest.raises(ValueError, match="same folds"):
        mean_over_masks(rows.iloc[:3], ["x"])
    summary = summarize_folds(pd.DataFrame({"x": [0.6, 0.8, np.nan, 0.7]}), ["x"])
    assert summary["x_mean"] == pytest.approx(0.7) and summary["x_n"] == 3
    assert summary["x_median"] == pytest.approx(0.7)
    assert (summary["x_min"], summary["x_max"]) == (0.6, 0.8)


def test_calibration_by_rep_pools_the_folds_of_each_repetition() -> None:
    _, time, event = _cohort(150, 10)
    labels = pd.DataFrame(
        {"time": time, "event": event}, index=pd.Index(np.arange(150) + 1, name="RID")
    )
    rng = np.random.default_rng(11)
    frames = []
    for rep in (1, 2):
        frames.append(
            pd.DataFrame(
                {
                    "rep": rep,
                    "RID": rng.permutation(labels.index.to_numpy()),
                    "surv_1095": rng.uniform(0.3, 0.9, size=150),
                }
            )
        )
    pred = pd.concat(frames, ignore_index=True)
    groups, summary = calibration_by_rep(pred, labels, 1095.0, n_bins=10)
    assert summary["rep"].tolist() == [1, 2] and (summary["n"] == 150).all()
    for rep in (1, 2):
        rows = pred[pred["rep"] == rep]
        lab = labels.loc[rows["RID"].to_numpy()]
        y = make_structured_target(lab["event"], lab["time"])
        direct = calibration_at(1095.0, rows["surv_1095"].to_numpy(), y, 10)
        got = summary[summary["rep"] == rep].iloc[0]
        assert got["slope"] == direct.attrs["slope"]
        assert got["intercept"] == direct.attrs["intercept"]
        pd.testing.assert_frame_equal(
            groups[groups["rep"] == rep].drop(columns="rep").reset_index(drop=True),
            direct.reset_index(drop=True),
            check_like=False,
        )
    twice = pd.concat([pred, pred.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="twice"):
        calibration_by_rep(twice, labels, 1095.0)


# -----------------------------------------------------------------------------
# The script on synthetic stores.
# -----------------------------------------------------------------------------

N_PATIENTS = 150
PROTEOME_FP = "f" * 64


def _labels() -> pd.DataFrame:
    signal, time, event = _cohort(N_PATIENTS, 20)
    rids = np.arange(800001, 800001 + N_PATIENTS)
    return pd.DataFrame(
        {"time": time, "event": event, "signal": signal}, index=rids
    ).rename_axis("RID")


def _splits(labels: pd.DataFrame, reps: list[int]) -> dict[int, list[dict[str, Any]]]:
    rids = labels.index.to_numpy()
    out = {}
    for rep in reps:
        rng = np.random.default_rng(300 + rep)
        fold = rng.permutation(np.arange(N_PATIENTS) % 5)
        folds = []
        for k in range(5):
            train = rids[fold != k]
            inner = rng.permutation(np.arange(train.size) % 3)
            folds.append(
                {
                    "outer_fold": k,
                    "train_rids": train.tolist(),
                    "val_rids": [],
                    "test_rids": rids[fold == k].tolist(),
                    "inner_folds": [
                        {
                            "train_rids": train[inner != j].tolist(),
                            "val_rids": train[inner == j].tolist(),
                        }
                        for j in range(3)
                    ],
                }
            )
        out[rep] = folds
    return out


def _write_store(
    root: Path,
    arm: str,
    labels: pd.DataFrame,
    splits: dict[int, list[dict[str, Any]]],
    masks: dict[str, float],
    *,
    family: str,
    fingerprint: str,
) -> None:
    """Predictions, fold table, metadata (and fit artifact) of one arm."""
    pred_dir, table_dir = root / "predictions", root / "folds"
    (pred_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    rows, table_rows, fits = [], [], []
    settings = EvalSettings(
        uno_tau_days=1461.0, auc_days={"auc_24": 730.0, "auc_36": 1095.0}
    )
    for mask, weight in masks.items():
        rng = np.random.default_rng(zlib.crc32(f"{arm}/{mask}".encode()))
        noise = rng.normal(size=N_PATIENTS)
        for rep, folds in splits.items():
            risk_all = pd.Series(
                weight * labels["signal"].to_numpy() + noise, index=labels.index
            )
            for fold in folds:
                k = int(fold["outer_fold"])
                test = fold["test_rids"]
                train = fold["train_rids"]
                risk = risk_all.loc[test].to_numpy()
                lab_tr, lab_te = labels.loc[train], labels.loc[test]
                y_train = make_structured_target(lab_tr["event"], lab_tr["time"])
                y_test = make_structured_target(lab_te["event"], lab_te["time"])
                if family == "cox":
                    surv = _cox_surv(risk, QUARTERLY)
                else:
                    ev = lab_tr["time"][lab_tr["event"]].to_numpy()
                    quantiles = np.quantile(ev, [0.2, 0.4, 0.6, 0.8])
                    bounds = [float(round(q)) for q in quantiles]
                    jitter_rng = np.random.default_rng(rep * 10 + k)
                    # The boundaries share one ordering (the summary risk's);
                    # 730 and 1,095 days get their own, as with trees or
                    # TabPFN evaluated off the boundaries.
                    surv = pd.DataFrame(
                        {
                            surv_column(t): np.exp(
                                -t
                                / 1500.0
                                * np.exp(risk + jitter_rng.normal(size=len(test)))
                            )
                            for t in (730.0, 1095.0)
                        }
                    )
                    for t in bounds:
                        surv[surv_column(t)] = np.exp(-t / 1500.0 * np.exp(risk))
                    risk = 1.0 - surv[[surv_column(t) for t in bounds]].mean(axis=1)
                    risk = risk.to_numpy()
                    if mask == next(iter(masks)):
                        fits.append(
                            {"rep": rep, "outer_fold": k, "mask_id": mask, "seed": -1}
                            | {f"t{j + 1}_days": b for j, b in enumerate(bounds)}
                        )
                frame = surv.assign(
                    rep=rep, outer_fold=k, RID=test, mask_id=mask, seed=-1, risk=risk
                )
                rows.append(frame)
                scores = score_fold(y_train, y_test, risk, settings)
                table_rows.append(
                    {
                        "rep": rep,
                        "outer_fold": k,
                        "mask_id": mask,
                        "n_train": len(train),
                        **scores,
                        "params": "{}",
                    }
                )
    pred = pd.concat(rows, ignore_index=True)
    keys = ["rep", "outer_fold", "RID", "mask_id", "seed", "risk"]
    pred = pred[keys + [c for c in pred.columns if c.startswith("surv_")]]
    pred.to_parquet(pred_dir / f"{arm}.parquet")
    table = pd.DataFrame(table_rows)[list(FOLD_TABLE_COLUMNS)]
    table.to_csv(table_dir / f"{arm}.csv", index=False, lineterminator="\n")
    if fits:
        pd.DataFrame(fits).to_parquet(pred_dir / "artifacts" / f"{arm}__fit.parquet")
    identity = {
        "arm": arm,
        "data_fingerprint": fingerprint,
        "uno_tau_days": 1461.0,
        "auc_days": {"auc_24": 730.0, "auc_36": 1095.0},
        "base_seed": 42,
        "remove_pc1": False,
        "runner_version": 1,
    }
    meta = {"identity": identity, "arm_config": {}, "files": {}, "store_name": arm}
    (pred_dir / f"{arm}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_base(path: Path, passed: bool) -> Path:
    text = f"preregistration:\n  g0_passed: {str(passed).lower()}\n"
    path.write_text(text, encoding="utf-8")
    return path


def _project(root: Path, gate_open: bool, labels_fp: str) -> tuple[Any, Path]:
    labels = _labels()
    splits = _splits(labels, [1, 2])
    perms = {f"perm_s{r:04d}": 0.3 for r in range(1, 4)}
    _write_store(root, "clinical_full", labels, splits, {"none": 1.2},
                 family="cox", fingerprint=labels_fp)  # fmt: skip
    _write_store(root, "pae_cox", labels, splits, {"expert_tau1": 1.0, **perms},
                 family="cox", fingerprint=PROTEOME_FP)  # fmt: skip
    for arm in ("logit_interval", "tabpfn_interval"):
        _write_store(root, arm, labels, splits, {"none": 0.9},
                     family="interval", fingerprint=PROTEOME_FP)  # fmt: skip
    real = OmegaConf.load(ROOT / "configs" / "experiment" / "metrics.yaml")
    block = OmegaConf.to_container(real["metrics"], resolve=False)
    assert isinstance(block, dict)
    block.update(
        {
            "reps": [1, 2],
            "uno_tau_days": 1461.0,
            "grid_candidates_days": QUARTERLY,
            "proteome_fingerprint": PROTEOME_FP,
            "n_permutations": 3,
            "calibration_bins": 5,
            "arms": [
                {"arm": "clinical_full", "masks": ["none"], "family": "cox",
                 "proteome": False},
                {"arm": "pae_cox", "masks": ["expert_tau1"], "family": "cox",
                 "proteome": True},
                {"arm": "pae_cox", "masks": "permuted", "family": "cox",
                 "proteome": True},
                {"arm": "logit_interval", "masks": ["none"], "family": "interval",
                 "proteome": True},
                {"arm": "tabpfn_interval", "masks": ["none"], "family": "interval",
                 "proteome": True},
            ],  # fmt: skip
            "outputs": {
                key: str(root / "out" / Path(str(value)).name)
                for key, value in block["outputs"].items()
            },
        }
    )
    base = OmegaConf.load(ROOT / "configs" / "base.yaml")
    nested = OmegaConf.to_container(base["nested_cv"], resolve=False)
    assert isinstance(nested, dict)
    nested["use_fold_cache"] = False
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "preregistration": {"g0_passed": gate_open},
            "data": {
                "outputs": {
                    "predictions_dir": str(root / "predictions"),
                    "fold_tables_dir": str(root / "folds"),
                    "nested_cv_checkpoint_dir": str(root / "ckpt"),
                }
            },
            "nested_cv": nested,
            "metrics": block,
        }
    )
    return cfg, _write_base(root / f"base_{gate_open}.yaml", gate_open)


def _fake_loaders(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    labels = _labels()
    splits = _splits(labels, [1, 2])
    calls: list[bool] = []

    def fake_load(cfg: object, *, with_proteomics: bool, base_yaml: Path | None = None):
        calls.append(with_proteomics)
        return make_cohort_data(
            labels.index.to_numpy(),
            labels["time"].to_numpy(),
            labels["event"].to_numpy(),
            pd.DataFrame(index=labels.index),
        )

    monkeypatch.setattr(script, "load_cohort_data", fake_load)
    monkeypatch.setattr(script, "load_repeated_splits", lambda cfg: splits)
    return calls


def _labels_fingerprint() -> str:
    labels = _labels()
    return make_cohort_data(
        labels.index.to_numpy(),
        labels["time"].to_numpy(),
        labels["event"].to_numpy(),
        pd.DataFrame(index=labels.index),
    ).fingerprint


def test_script_on_synthetic_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    calls = _fake_loaders(script, monkeypatch)
    labels_fp = _labels_fingerprint()

    # Gate closed: nothing is read or written.
    cfg, base = _project(tmp_path / "closed", False, labels_fp)
    with pytest.raises(G0NotPassedError):
        script.run_secondary_metrics(cfg, base_yaml=base)
    assert not calls and not (tmp_path / "closed" / "out").exists()

    cfg, base = _project(tmp_path / "open", True, labels_fp)
    result = script.run_secondary_metrics(cfg, base_yaml=base)
    assert calls == [False]  # labels only, never the proteome
    table = result["table"].set_index(["arm", "masks"])
    assert len(table) == 5 and (table["n_folds"] == 10).all()
    assert table.loc[("pae_cox", "permuted"), "n_masks"] == 3
    cox = table[table["family"] == "cox"]
    interval = table[table["family"] == "interval"]
    assert cox["ibs_grid_n"].eq(10).all() and cox["ibs_boundaries_n"].eq(0).all()
    assert interval["ibs_boundaries_n"].eq(10).all()
    assert interval["ibs_grid_n"].eq(0).all()
    # Cox: 1 − Ŝ(t) and the risk order patients alike; intervals: they do not.
    assert cox["auc_730_max_abs_diff_risk"].max() < 1e-12
    assert interval["auc_730_max_abs_diff_risk"].min() > 1e-4
    # The fold values are the toolkit's on one fold of one interval arm.
    folds = result["folds"]
    one = folds[
        (folds["arm"] == "tabpfn_interval")
        & (folds["rep"] == 2)
        & (folds["outer_fold"] == 3)
    ].iloc[0]
    pred = pd.read_parquet(
        tmp_path / "open" / "predictions" / "tabpfn_interval.parquet"
    )
    labels = _labels()
    split = _splits(labels, [1, 2])[2][3]
    rows = pred[(pred["rep"] == 2) & (pred["outer_fold"] == 3)].set_index("RID")
    rows = rows.loc[split["test_rids"]]
    lab_tr, lab_te = labels.loc[split["train_rids"]], labels.loc[split["test_rids"]]
    y_train = make_structured_target(lab_tr["event"], lab_tr["time"])
    y_test = make_structured_target(lab_te["event"], lab_te["time"])
    s730 = rows["surv_730"].to_numpy()
    assert one["auc_730"] == time_dependent_auc(y_train, y_test, 1 - s730, [730.0])[0]
    capped, _ = censor_beyond(y_test, float(y_train["time"].max()))
    assert one["brier_730"] == brier_ipcw(y_train, capped, s730, 730.0)
    # Calibration groups only for single-mask rows; one row per repetition.
    assert set(result["calibration"]["masks"]) == {"none", "expert_tau1"}
    assert len(result["calibration_reps"]) == 5 * 2
    out = tmp_path / "open" / "out"
    names = {p.name for p in out.iterdir()}
    assert names == {
        "secondary_metrics.csv",
        "secondary_metrics_folds.csv",
        "secondary_metrics_calibration.csv",
        "secondary_metrics_calibration_reps.csv",
        "secondary_metrics.tex",
        "secondary_metrics_brier.tex",
        "secondary_metrics_compact.tex",
        "secondary_metrics.txt",
    }
    # The compact table: a header and one row per arm row, at 1,095 days.
    compact = (out / "secondary_metrics_compact.tex").read_text(encoding="utf-8")
    body = [line for line in compact.splitlines() if line.endswith("\\\\")]
    assert len(body) == 1 + len(table)
    assert "AUC\\\\1.095" in body[0] and "Pendiente" in body[0]
    # Aggregates only: no patient identifier in any output.
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8")
        found = [r for r in labels.index if re.search(rf"(?<![\d.]){r}(?![\d.])", text)]
        assert not found, path.name


def test_script_refuses_inconsistent_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    _fake_loaders(script, monkeypatch)
    labels_fp = _labels_fingerprint()
    # A store written on other data.
    cfg, base = _project(tmp_path / "fp", True, "0" * 64)
    with pytest.raises(RuntimeError, match="fingerprint"):
        script.run_secondary_metrics(cfg, base_yaml=base)
    # Another metric setting.
    cfg, base = _project(tmp_path / "tau", True, labels_fp)
    meta_path = tmp_path / "tau" / "predictions" / "pae_cox.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["identity"]["uno_tau_days"] = 1460.0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="uno_tau_days"):
        script.run_secondary_metrics(cfg, base_yaml=base)
    # A fold table whose Uno's C the recomputation does not reproduce.
    cfg, base = _project(tmp_path / "uno", True, labels_fp)
    table_path = tmp_path / "uno" / "folds" / "logit_interval.csv"
    table = pd.read_csv(table_path)
    table.loc[0, "uno_c"] += 0.01
    table.to_csv(table_path, index=False, lineterminator="\n")
    with pytest.raises(RuntimeError, match="uno_c"):
        script.run_secondary_metrics(cfg, base_yaml=base)
    # A fold table that disagrees with its predictions.
    cfg, base = _project(tmp_path / "pairs", True, labels_fp)
    table_path = tmp_path / "pairs" / "folds" / "clinical_full.csv"
    table = pd.read_csv(table_path)
    table.loc[0, "n_concordant"] += 1.0
    table.to_csv(table_path, index=False, lineterminator="\n")
    with pytest.raises(RuntimeError, match="pair counts"):
        script.run_secondary_metrics(cfg, base_yaml=base)
    assert not (tmp_path / "pairs" / "out").exists()


def test_real_secondary_metrics_table() -> None:
    """The written table of the real run (skips without it; aggregates only)."""
    path = ROOT / "reports" / "tables" / "secondary_metrics.csv"
    if not path.exists():
        pytest.skip("secondary_metrics.csv not written yet.")
    table = pd.read_csv(path, keep_default_na=False, na_values=[""])
    assert len(table) == 14 and (table["n_folds"] == 25).all()
    for column in ("uno_c", "auc_730", "auc_1095", "brier_730", "brier_1095",
                   "bridge_auc", "cal_slope_fold"):  # fmt: skip
        assert (table[f"{column}_n"] == 25).all(), column
    cox = table[table["family"] == "cox"]
    interval = table[table["family"] == "interval"]
    assert len(cox) == 11 and len(interval) == 3
    assert (cox["ibs_grid_n"] == 25).all() and (cox["ibs_boundaries_n"] == 0).all()
    assert (interval["ibs_boundaries_n"] == 25).all()
    for column in ("uno_c_mean", "auc_730_mean", "auc_1095_mean", "bridge_auc_mean"):
        assert table[column].between(0.5, 1.0).all(), column
    for column in ("brier_730_mean", "brier_1095_mean"):
        assert table[column].between(0.0, 0.25).all(), column
    # Uno's C equals the fold means of the runner's tables (the primary arm table).
    arms = pd.read_csv(ROOT / "reports" / "tables" / "primary_contrasts_arms.csv")
    single = arms[arms["n_masks"] == 1].set_index("arm")
    for _, row in table[table["n_masks"] == 1].iterrows():
        if row["arm"] in single.index and row["masks"] in ("none", "expert_tau1"):
            assert row["uno_c_mean"] == pytest.approx(
                single.loc[row["arm"], "uno_c"], abs=1e-12
            )
    # Single Cox fits and the interval logistic: the two AUC versions agree.
    agree = table[
        table["arm"].isin(
            ["clinical_light", "clinical_full", "clinical_csf", "coxnet", "pca_cox",
             "logit_interval"]
        )
    ]  # fmt: skip
    assert (agree["auc_730_max_abs_diff_risk"] < 1e-12).all()
