"""Tests of the shared per-fold preprocessing pipeline.

Everything runs on small synthetic matrices with plate effects, a dominant
axis and scattered NaN, except the last test, which runs repetition 1, outer
fold 0 of the real proteome and skips when the data are absent. Assertion
messages give counts, never RIDs.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.decomposition import PCA

from tfm.data import fold_pipeline
from tfm.data.fold_pipeline import (
    OUTPUT_DTYPE,
    FoldInputs,
    FoldSpec,
    fold_cache_dir,
    fold_matrices,
    iter_folds,
    preprocess_fold,
    preprocess_fold_cached,
    read_fold_inputs,
)
from tfm.data.preprocessing import (
    apply_combat,
    apply_median_imputer,
    apply_remove_pc1,
    apply_zscore,
    fit_median_imputer,
    fit_remove_pc1,
    fit_zscore,
)
from tfm.data.repeated_splits import make_repeated_splits, read_repeated_splits
from tfm.data.splits import EXPECTED_COHORT_N

_ROOT = Path(__file__).resolve().parents[1]
_LOG2_PARQUET = _ROOT / "data" / "interim" / "somascan_log2.parquet"
_BATCH_PARQUET = _ROOT / "data" / "interim" / "batch_metadata.parquet"
_CV_SPLITS_PKL = _ROOT / "data" / "processed" / "cv_splits.pkl"
_REP1_SHA256 = "2bed70036cf0f345617335622a7141c79590e97002d4ec05d1833d1832db67ed"

_PLATES = tuple(f"P{k:02d}" for k in range(6))
# Train-fold tolerance band for the float32 outputs (mean ≈ 0, sd ≈ 1).
_CHECK_TOL = 1e-5

# Audit fields computed from the train rows only.
_TRAIN_SIDE_FIELDS = (
    "n_train",
    "n_proteins",
    "ref_plate",
    "ref_plate_n_train",
    "n_train_plates",
    "n_train_plates_lt3",
    "train_nan_fraction",
    "n_zero_variance",
    "train_max_abs_mean",
    "train_max_abs_sd_dev",
    "pc1_removed",
    "pc1_explained_variance",
)


# -----------------------------------------------------------------------------
# Fixtures.
# -----------------------------------------------------------------------------


def _synthetic_inputs(
    *,
    n_per_plate: int = 10,
    n_proteins: int = 40,
    nan_fraction: float = 0.03,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Log2-like matrix with plate effects, a dominant axis and NaN cells.

    The RID index is unsorted, like ``somascan_log2.parquet``.
    """
    rng = np.random.default_rng(seed)
    n_plates = len(_PLATES)
    n = n_per_plate * n_plates
    rids = rng.permutation(np.arange(1000, 1000 + n)).astype(np.int64)
    plate_idx = np.repeat(np.arange(n_plates), n_per_plate)
    alpha = rng.normal(10.0, 0.5, size=n_proteins)
    gamma = rng.normal(0.0, 0.4, size=(n_plates, n_proteins))
    delta = rng.uniform(0.8, 1.3, size=n_plates)
    factor = rng.normal(size=n)
    loading = rng.normal(0.8, 0.2, size=n_proteins)
    noise = rng.normal(size=(n, n_proteins))
    values = (
        alpha
        + gamma[plate_idx]
        + np.outer(factor, loading)
        + delta[plate_idx, None] * noise
    )
    values[rng.random(values.shape) < nan_fraction] = np.nan
    X = pd.DataFrame(
        values,
        index=pd.Index(rids, name="RID"),
        columns=pd.Index([f"S{k:04d}-1" for k in range(n_proteins)], name="SeqId"),
    )
    batch = pd.Series(
        np.asarray(_PLATES)[plate_idx], index=X.index, dtype="string", name="plate_id"
    )
    return X, batch


def _split(
    batch: pd.Series, n_test: dict[str, int], n_train: dict[str, int] | None = None
) -> tuple[list[int], list[int]]:
    """Per-plate split: ``n_test[p]`` test RIDs, then ``n_train[p]`` (or all
    the rest) train RIDs of each plate; both lists sorted."""
    train: list[int] = []
    test: list[int] = []
    for plate in _PLATES:
        rids = sorted(int(r) for r in batch.index[batch == plate])
        k = n_test.get(plate, 2)
        test += rids[:k]
        rest = rids[k:]
        if n_train is not None and plate in n_train:
            rest = rest[: n_train[plate]]
        train += rest
    return sorted(train), sorted(test)


def _default_split(batch: pd.Series) -> tuple[list[int], list[int]]:
    return _split(batch, {})


def _strat_frame(seed: int = 0) -> pd.DataFrame:
    """339 subjects with random RIDs, event and APOE4 carrier status."""
    rng = np.random.default_rng(seed)
    rids = np.sort(
        rng.choice(np.arange(1, 10_000), size=EXPECTED_COHORT_N, replace=False)
    )
    return pd.DataFrame(
        {
            "event": rng.integers(0, 2, size=EXPECTED_COHORT_N),
            "APOE4_carrier": rng.integers(0, 2, size=EXPECTED_COHORT_N),
        },
        index=pd.Index(rids.astype(np.int64), name="RID"),
    )


def _manual_chain(
    X: pd.DataFrame,
    batch: pd.Series,
    train: list[int],
    test: list[int],
    *,
    remove_pc1: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pipeline order, chained by hand from the preprocessing primitives."""
    c_tr, c_te = apply_combat(
        X.loc[train], batch.loc[train], X.loc[test], batch.loc[test]
    )
    medians = fit_median_imputer(c_tr)
    i_tr = apply_median_imputer(c_tr, medians)
    i_te = apply_median_imputer(c_te, medians)
    means, stds = fit_zscore(i_tr)
    z_tr = apply_zscore(i_tr, means, stds)
    z_te = apply_zscore(i_te, means, stds)
    if remove_pc1:
        pc1 = fit_remove_pc1(z_tr)
        z_tr = apply_remove_pc1(z_tr, pc1)
        z_te = apply_remove_pc1(z_te, pc1)
    return z_tr.astype(np.float32), z_te.astype(np.float32)


# -----------------------------------------------------------------------------
# Core tests of the fold pipeline.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("remove_pc1", [False, True])
def test_fold_pipeline_no_leakage(remove_pc1: bool) -> None:
    """Changing the held-out rows (values, NaN, plates) leaves train identical."""
    X, batch = _synthetic_inputs()
    train, test = _default_split(batch)
    base = preprocess_fold(X, batch, train, test, remove_pc1=remove_pc1)

    rng = np.random.default_rng(1)
    X_changed = X.copy()
    new_values = rng.normal(50.0, 5.0, size=(len(test), X.shape[1]))
    new_values[rng.random(new_values.shape) < 0.2] = np.nan
    X_changed.loc[test, :] = new_values
    batch_changed = batch.copy()
    batch_changed.loc[test[:3]] = "P99"  # a plate absent from train
    changed = preprocess_fold(
        X_changed, batch_changed, train, test, remove_pc1=remove_pc1
    )

    assert_frame_equal(changed.X_train, base.X_train, check_exact=True)
    for field in _TRAIN_SIDE_FIELDS:
        assert getattr(changed.audit, field) == getattr(base.audit, field), field
    assert not np.allclose(changed.X_test.to_numpy(), base.X_test.to_numpy())

    # Each held-out row is transformed on its own: changing one row leaves the
    # other held-out rows unchanged too.
    X_one = X.copy()
    X_one.loc[test[0], :] = X_one.loc[test[0], :] + 3.0
    one = preprocess_fold(X_one, batch, train, test, remove_pc1=remove_pc1)
    assert_frame_equal(one.X_train, base.X_train, check_exact=True)
    assert_frame_equal(
        one.X_test.loc[test[1:]], base.X_test.loc[test[1:]], check_exact=True
    )


def test_fold_pipeline_order() -> None:
    """Output = ComBat → median → z-score (→ PC1 removal), each fit on train."""
    X, batch = _synthetic_inputs()
    train, test = _default_split(batch)
    assert X.loc[train].isna().to_numpy().any(), "fixture needs NaN in train"

    for remove_pc1 in (False, True):
        fm = preprocess_fold(X, batch, train, test, remove_pc1=remove_pc1)
        exp_tr, exp_te = _manual_chain(X, batch, train, test, remove_pc1=remove_pc1)
        assert_frame_equal(fm.X_train, exp_tr, check_exact=True)
        assert_frame_equal(fm.X_test, exp_te, check_exact=True)
        assert fm.train_rids == tuple(train)
        assert fm.test_rids == tuple(test)
        assert list(fm.X_train.index) == train  # split order, not input order
        assert all(dt == np.dtype(OUTPUT_DTYPE) for dt in fm.X_train.dtypes)
        assert fm.audit.pc1_removed is remove_pc1

    # Another order (imputing before ComBat) gives a different matrix, so the
    # comparison above does pin the order.
    medians_raw = fit_median_imputer(X.loc[train])
    c_tr, _ = apply_combat(
        apply_median_imputer(X.loc[train], medians_raw),
        batch.loc[train],
        apply_median_imputer(X.loc[test], medians_raw),
        batch.loc[test],
    )
    means, stds = fit_zscore(c_tr)
    other = apply_zscore(c_tr, means, stds).to_numpy()
    fixed = preprocess_fold(X, batch, train, test).X_train.to_numpy()
    assert np.max(np.abs(other - fixed)) > 1e-3


def test_remove_pc1_uses_train_only() -> None:
    """PC1 is fitted on train only and removed from test along that direction."""
    rng = np.random.default_rng(3)
    p = 30
    w_train = rng.normal(size=p)
    w_test = rng.normal(size=p)
    X_train = pd.DataFrame(
        np.outer(rng.normal(size=50), 3.0 * w_train) + rng.normal(size=(50, p)),
        columns=pd.Index([f"S{k}" for k in range(p)], name="SeqId"),
    )
    X_test = pd.DataFrame(
        np.outer(rng.normal(size=40), 10.0 * w_test) + rng.normal(size=(40, p)),
        index=pd.RangeIndex(100, 140),
        columns=X_train.columns,
    )

    assert list(inspect.signature(fit_remove_pc1).parameters) == ["X_train"]
    pc1 = fit_remove_pc1(X_train)
    v = pc1.loadings.to_numpy()
    c = pc1.center.to_numpy()

    # Known case: the direction and variance share of a full-SVD PCA.
    pca = PCA(n_components=1, svd_solver="full").fit(X_train.to_numpy())
    assert abs(abs(float(pca.components_[0] @ v)) - 1.0) < 1e-10
    assert pc1.explained_variance_ratio == pytest.approx(
        float(pca.explained_variance_ratio_[0]), rel=1e-10
    )
    assert np.linalg.norm(v) == pytest.approx(1.0)
    assert v[np.argmax(np.abs(v))] > 0  # deterministic sign
    np.testing.assert_allclose(c, X_train.mean(axis=0).to_numpy(), atol=1e-12)

    # A fit that saw the test rows would point elsewhere.
    pc1_all = fit_remove_pc1(pd.concat([X_train, X_test]))
    assert abs(float(pc1_all.loadings.to_numpy() @ v)) < 0.99

    # Test rows lose their component along the train direction, measured from
    # the train center, and nothing else.
    out_test = apply_remove_pc1(X_test, pc1)
    expected = X_test.to_numpy() - np.outer((X_test.to_numpy() - c) @ v, v)
    np.testing.assert_allclose(out_test.to_numpy(), expected, rtol=0, atol=1e-12)
    assert np.abs((out_test.to_numpy() - c) @ v).max() < 1e-10
    out_train = apply_remove_pc1(X_train, pc1)
    assert np.abs((out_train.to_numpy() - c) @ v).max() < 1e-10
    np.testing.assert_allclose(out_train.mean(axis=0).to_numpy(), c, atol=1e-12)
    assert out_test.index.equals(X_test.index)
    assert out_test.columns.equals(X_test.columns)

    with pytest.raises(ValueError, match="columns"):
        apply_remove_pc1(X_test.iloc[:, ::-1], pc1)
    with pytest.raises(ValueError, match="NaN"):
        fit_remove_pc1(X_train.mask(X_train > 2.5))


def test_fold_cache_invalidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hit equals a fresh run; RIDs, inputs, variant, files and version miss."""
    X, batch = _synthetic_inputs()
    train, test = _default_split(batch)
    inputs = FoldInputs(X_log2=X, batch=batch, input_sha256="0" * 64)
    cache_dir = fold_cache_dir(tmp_path, 1, 0)
    assert cache_dir == tmp_path / "rep1" / "outer0"
    assert fold_cache_dir(tmp_path, 2, 3, 1) == tmp_path / "rep2" / "outer3" / "inner1"

    def run(
        inp: FoldInputs = inputs,
        tr: list[int] = train,
        te: list[int] = test,
        remove_pc1: bool = False,
    ) -> fold_pipeline.FoldMatrices:
        return preprocess_fold_cached(
            inp, tr, te, cache_dir=cache_dir, remove_pc1=remove_pc1
        )

    fresh = preprocess_fold(X, batch, train, test)
    first = run()
    assert not first.audit.cache_hit
    assert (cache_dir / "zscore_meta.json").exists()
    assert_frame_equal(first.X_train, fresh.X_train, check_exact=True)

    hit = run()
    assert hit.audit.cache_hit
    assert_frame_equal(hit.X_train, fresh.X_train, check_exact=True)
    assert_frame_equal(hit.X_test, fresh.X_test, check_exact=True)
    assert replace(hit.audit, cache_hit=False) == first.audit
    assert hit.train_rids == tuple(train)

    # The RID lists change: miss, then hit; the old lists miss again.
    train2, test2 = train[1:], sorted([*test, train[0]])
    moved = run(tr=train2, te=test2)
    assert not moved.audit.cache_hit
    assert moved.X_train.shape[0] == len(train2)
    assert run(tr=train2, te=test2).audit.cache_hit
    assert not run().audit.cache_hit

    # The input files change (another fingerprint): miss.
    inputs2 = replace(inputs, input_sha256="1" * 64)
    assert not run(inp=inputs2).audit.cache_hit
    assert run(inp=inputs2).audit.cache_hit

    # The PC1 variant has its own entry and leaves the base one valid.
    assert not run(inp=inputs2, remove_pc1=True).audit.cache_hit
    assert run(inp=inputs2, remove_pc1=True).audit.cache_hit
    assert run(inp=inputs2).audit.cache_hit

    # A damaged file: miss, and the recomputed matrices equal a fresh run.
    (cache_dir / "zscore_train.parquet").write_bytes(b"not a parquet file")
    repaired = run(inp=inputs2)
    assert not repaired.audit.cache_hit
    assert_frame_equal(repaired.X_train, fresh.X_train, check_exact=True)
    assert run(inp=inputs2).audit.cache_hit

    # Unreadable metadata: miss.
    (cache_dir / "zscore_meta.json").write_text("{", encoding="utf-8")
    assert not run(inp=inputs2).audit.cache_hit

    # A new pipeline version: miss.
    monkeypatch.setattr(fold_pipeline, "PIPELINE_VERSION", 2)
    assert not run(inp=inputs2).audit.cache_hit
    assert run(inp=inputs2).audit.cache_hit

    # fold_matrices gives the same matrices with and without the cache.
    spec = FoldSpec(1, 0, None, tuple(train), tuple(test))
    no_cache = fold_matrices(inputs2, spec)
    with_cache = fold_matrices(inputs2, spec, cache_root=tmp_path)
    assert_frame_equal(no_cache.X_train, with_cache.X_train, check_exact=True)
    assert_frame_equal(no_cache.X_test, with_cache.X_test, check_exact=True)


# -----------------------------------------------------------------------------
# Further tests.
# -----------------------------------------------------------------------------


def test_fold_inputs_fingerprint_tracks_files(tmp_path: Path) -> None:
    """The cache fingerprint is the sha256 of the two input files."""
    X, batch = _synthetic_inputs()
    log2_path = tmp_path / "somascan_log2.parquet"
    batch_path = tmp_path / "batch_metadata.parquet"
    X.to_parquet(log2_path)
    batch.to_frame().to_parquet(batch_path)

    inputs = read_fold_inputs(log2_path, batch_path)
    assert inputs.X_log2.shape == X.shape
    assert inputs.batch.index.equals(X.index)
    assert read_fold_inputs(log2_path, batch_path).input_sha256 == inputs.input_sha256

    X2 = X.copy()
    X2.iloc[0, 0] = 0.0
    X2.to_parquet(log2_path)
    assert read_fold_inputs(log2_path, batch_path).input_sha256 != inputs.input_sha256

    batch.drop(batch.index[0]).to_frame().to_parquet(batch_path)
    with pytest.raises(ValueError, match="differ"):
        read_fold_inputs(log2_path, batch_path)


def test_iter_folds_outer_and_inner() -> None:
    """Outer specs are train/test, inner specs inner train/val, in order."""
    frame = _strat_frame()
    splits = make_repeated_splits(frame, (42, 43), n_outer=5, n_inner=3)
    cohort = {int(r) for r in frame.index}

    outer = list(iter_folds(splits, "outer"))
    assert [(s.rep, s.outer, s.inner) for s in outer] == [
        (r, k, None) for r in (1, 2) for k in range(5)
    ]
    for rep in (1, 2):
        specs = [s for s in outer if s.rep == rep]
        assert set().union(*(set(s.eval_rids) for s in specs)) == cohort
        assert sum(len(s.eval_rids) for s in specs) == len(cohort)
        for s in specs:
            assert s.level == "outer"
            assert not set(s.train_rids) & set(s.eval_rids)
            assert set(s.train_rids) | set(s.eval_rids) == cohort

    inner = list(iter_folds(splits, "inner"))
    assert [(s.rep, s.outer, s.inner) for s in inner] == [
        (r, k, j) for r in (1, 2) for k in range(5) for j in range(3)
    ]
    outer_train = {(s.rep, s.outer): set(s.train_rids) for s in outer}
    for s in inner:
        assert s.level == "inner"
        assert not set(s.train_rids) & set(s.eval_rids)
        assert set(s.train_rids) | set(s.eval_rids) == outer_train[(s.rep, s.outer)]

    with pytest.raises(ValueError, match="level"):
        list(iter_folds(splits, "test"))  # type: ignore[arg-type]
    bad = {1: [dict(splits[1][0], val_rids=[splits[1][0]["train_rids"][0]])]}
    with pytest.raises(ValueError, match="val_rids"):
        list(iter_folds(bad, "outer"))


def test_fold_audit_counts_plates() -> None:
    """Absent and small plates are counted; ComBat leaves the former as is."""
    X, batch = _synthetic_inputs()
    # P05: 0 train / 4 test; P04: 1 train / 3 test; P03: 2 train / 2 test.
    train, test = _split(
        batch, {"P05": 4, "P04": 3, "P03": 2}, {"P05": 0, "P04": 1, "P03": 2}
    )
    fm = preprocess_fold(X, batch, train, test)
    a = fm.audit
    assert a.n_train == len(train) and a.n_test == len(test)
    assert a.n_train_plates == 5
    assert a.n_train_plates_lt3 == 2
    assert a.n_test_plates == 6
    assert a.n_test_plate_absent == 4
    assert a.n_test_plate_lt3 == 5
    assert a.n_test_unadjusted == 7
    assert a.n_plates_absent == 1
    assert a.n_plates_lt3 == 2
    assert a.ref_plate_n_train == 8
    assert a.seconds_total >= a.seconds_combat >= 0.0
    assert a.train_max_abs_mean < _CHECK_TOL
    assert a.train_max_abs_sd_dev < _CHECK_TOL

    # Held-out patients on a plate without train patients skip ComBat (exactly),
    # and so do those on a plate with one train patient (identity parameters,
    # equal up to rounding): their output is the train imputation and z-score
    # of their raw values (ADR-0013 #3, ADR-0014).
    c_tr, _ = apply_combat(X.loc[train], batch.loc[train], X.loc[test], batch.loc[test])
    medians = fit_median_imputer(c_tr)
    means, stds = fit_zscore(apply_median_imputer(c_tr, medians))
    for plate, atol in (("P05", 0.0), ("P04", 1e-5)):
        rows = [r for r in test if batch.loc[r] == plate]
        expected = apply_zscore(
            apply_median_imputer(X.loc[rows], medians), means, stds
        ).astype(np.float32)
        np.testing.assert_allclose(
            fm.X_test.loc[rows].to_numpy(), expected.to_numpy(), rtol=0, atol=atol
        )


def test_preprocess_fold_rejects_bad_rids() -> None:
    """Overlap, repeats, unknown RIDs and an empty train fold are refused."""
    X, batch = _synthetic_inputs()
    train, test = _default_split(batch)
    cases = [
        (train, [*test, train[0]], "both train and test"),
        ([*train, train[0]], test, "repeats"),
        (train, [*test, 999_999], "not in X_log2"),
        ([], test, "empty"),
    ]
    for tr, te, message in cases:
        with pytest.raises(ValueError, match=message) as excinfo:
            preprocess_fold(X, batch, tr, te)
        assert str(train[0]) not in str(excinfo.value)
    with pytest.raises(ValueError, match="no plate"):
        preprocess_fold(X, batch.drop(train[0]), train, test)


def test_fold_pipeline_real_rep1_outer0() -> None:
    """The train band on the real proteome: repetition 1, outer fold 0."""
    if not (
        _LOG2_PARQUET.exists() and _BATCH_PARQUET.exists() and _CV_SPLITS_PKL.exists()
    ):
        pytest.skip("Real proteome or cv_splits.pkl not present.")
    inputs = read_fold_inputs(_LOG2_PARQUET, _BATCH_PARQUET)
    splits = read_repeated_splits(
        {1: _CV_SPLITS_PKL},
        n_outer=5,
        n_inner=3,
        expected_sha256={1: _REP1_SHA256},
    )
    spec = next(iter_folds(splits, "outer"))
    assert (spec.rep, spec.outer) == (1, 0)
    fm = fold_matrices(inputs, spec)

    assert fm.X_train.shape == (len(spec.train_rids), 7005)
    assert fm.X_test.shape == (len(spec.eval_rids), 7005)
    for frame in (fm.X_train, fm.X_test):
        assert all(dt == np.dtype(OUTPUT_DTYPE) for dt in frame.dtypes)
        assert np.isfinite(frame.to_numpy()).all()
    values = fm.X_train.to_numpy(dtype=np.float64)
    assert np.abs(values.mean(axis=0)).max() < _CHECK_TOL
    assert np.abs(values.std(axis=0) - 1.0).max() < _CHECK_TOL
    assert fm.audit.n_zero_variance == 0
    assert fm.audit.n_train_plates == 36
