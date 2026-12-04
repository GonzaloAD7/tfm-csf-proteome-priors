"""Tests of the co-expression masks (ADR-0021 § 4).

Unit tests run on small synthetic matrices and masks. The fold-level tests run
the shared fold pipeline on a synthetic proteome with plates; the script
test runs ``scripts/05d_coexpression_masks.py`` on a synthetic project whose
outcome files sit next to its inputs and must never be opened. The last test
reads the table written by the real run (aggregates only) and skips without
it. Assertion messages give counts, never RIDs.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from omegaconf import DictConfig, OmegaConf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from tfm.data import coexpression as cx
from tfm.data.coexpression import (
    COEXP_STREAM,
    ExpertLayout,
    build_fold_coexpression,
    coexp_file_name,
    coexp_key,
    coexp_mask_checks,
    coexp_mask_id,
    coexp_rng,
    fold_coexpression_mask,
    load_cached_mask,
    parse_coexp_mask_id,
    read_expert_layout,
    read_manifest,
    train_matrix_sha256,
    write_fold_masks,
    write_manifest,
)
from tfm.data.fold_pipeline import FoldInputs, FoldSpec, fold_matrices
from tfm.data.masks import (
    best_match_jaccard,
    centered_ranks,
    coexpression_mask,
    coexpression_modules,
    embed_rows,
    hierarchical_modules,
    module_summary,
    non_constant_columns,
    save_mask_npz,
    sha256_file,
    spearman_correlation,
)
from tfm.data.preprocessing import apply_remove_pc1, fit_remove_pc1
from tfm.data.repeated_splits import make_repeated_splits, serialize_splits
from tfm.data.splits import EXPECTED_COHORT_N
from tfm.models.pathway_ae import PathwayAutoencoder

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "05d_coexpression_masks.py"
_REAL_TABLE = _ROOT / "reports" / "tables" / "coexpression_masks.csv"
_REAL_MASKS = _ROOT / "data" / "processed" / "masks"
_SEEDS = (42, 43, 44, 45, 46)


# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


def _expert(
    n_rows: int = 40, sizes: tuple[int, ...] = (4, 6, 8, 5, 7), seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Expert-like mask with the dense block on every fourth row."""
    rng = np.random.default_rng(seed)
    unassigned = np.arange(3, n_rows, 4)
    assigned = np.setdiff1d(np.arange(n_rows), unassigned)
    mask = np.zeros((n_rows, len(sizes)), dtype=bool)
    for j, size in enumerate(sizes):
        mask[rng.choice(assigned, size=size, replace=False), j] = True
    for row in assigned[mask[assigned].sum(axis=1) == 0]:
        mask[row, rng.integers(0, len(sizes))] = True
    return mask, unassigned


def _train_frame(n: int = 60, p: int = 40, seed: int = 0) -> pd.DataFrame:
    """Float32 z-scored matrix with three blocks of correlated proteins."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n, 3))
    loadings = np.zeros((3, p))
    groups = rng.integers(0, 3, size=p)
    loadings[groups, np.arange(p)] = rng.uniform(0.6, 1.2, size=p) * rng.choice(
        [-1.0, 1.0], size=p
    )
    values = factors @ loadings + 0.5 * rng.normal(size=(n, p))
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    return pd.DataFrame(
        values.astype(np.float32),
        index=pd.Index(np.arange(10_000, 10_000 + n), name="RID"),
        columns=pd.Index([f"S{j:04d}-1" for j in range(p)], name="SeqId"),
    )


def _fold_inputs(n: int = 80, p: int = 40, seed: int = 0) -> FoldInputs:
    """Log2-like proteome with plate effects and NaN, as the fold pipeline reads."""
    rng = np.random.default_rng(seed)
    rids = pd.Index(rng.permutation(np.arange(500_000, 500_000 + n)), name="RID")
    plates = np.array([f"P{k}" for k in range(4)])[np.arange(n) % 4]
    factor = rng.normal(size=n)
    values = (
        10.0
        + np.outer(factor, rng.uniform(0.5, 1.2, size=p))
        + 0.4 * (np.arange(n) % 4)[:, None]
        + rng.normal(size=(n, p))
    )
    values[rng.random(values.shape) < 0.02] = np.nan
    X = pd.DataFrame(
        values, index=rids, columns=pd.Index([f"S{j:04d}-1" for j in range(p)])
    )
    batch = pd.Series(plates, index=rids, dtype="string", name="plate_id")
    return FoldInputs(X_log2=X, batch=batch, input_sha256="synthetic")


def _layout(seed: int = 0) -> tuple[ExpertLayout, np.ndarray]:
    mask, unassigned = _expert(seed=seed)
    return ExpertLayout.from_mask(mask, unassigned), mask


# -----------------------------------------------------------------------------
# Spearman correlation.
# -----------------------------------------------------------------------------


def test_spearman_matches_scipy() -> None:
    """Average-rank Spearman, ties included; constant columns get 0."""
    rng = np.random.default_rng(1)
    X = np.round(rng.normal(size=(37, 9)), 1)  # rounding creates ties
    X[:, 4] = X[:, 2] ** 3  # monotone: ρ = 1
    X[:5, 6] = np.median(X[:, 6])  # imputed-median-like ties
    rho = spearman_correlation(X.astype(np.float32))
    expected = spearmanr(X.astype(np.float32)).statistic
    np.testing.assert_allclose(rho, expected, atol=1e-12)
    assert rho[2, 4] == pytest.approx(1.0)

    X[:, 7] = 3.0
    rho = spearman_correlation(X)
    assert np.all(rho[7, np.arange(9) != 7] == 0.0)
    assert np.all(rho[:, 7][np.arange(9) != 7] == 0.0)
    assert rho[7, 7] == 1.0
    assert np.isfinite(rho).all()
    assert non_constant_columns(X).tolist() == [0, 1, 2, 3, 4, 5, 6, 8]


def test_spearman_cross_products_exact() -> None:
    """Rank cross-products are exact: order of summation cannot change them."""
    rng = np.random.default_rng(2)
    X = np.round(rng.normal(size=(271, 30)), 2).astype(np.float32)
    ranks = centered_ranks(X)
    doubled = 2.0 * ranks
    assert np.array_equal(doubled, np.round(doubled))  # multiples of 1/2
    integer = doubled.astype(np.int64)
    exact = (integer.T @ integer).astype(np.float64) / 4.0
    assert np.array_equal(ranks.T @ ranks, exact)
    rho = spearman_correlation(X)
    assert np.array_equal(rho, rho.T)
    perm = rng.permutation(X.shape[0])
    assert np.array_equal(spearman_correlation(X[perm]), rho)


# -----------------------------------------------------------------------------
# Modules.
# -----------------------------------------------------------------------------


def test_coexpression_sizes_match() -> None:
    """Every module has exactly the expert node's size."""
    X = _train_frame().to_numpy()
    for sizes in ([4, 6, 8, 5, 7], [1, 40, 2, 39, 20], list(range(1, 21))):
        mask = coexpression_mask(X, sizes, np.random.default_rng(3))
        assert mask.shape == (40, len(sizes))
        assert mask.sum(axis=0).tolist() == sizes
    layout, _ = _layout()
    fold = build_fold_coexpression(
        _train_frame(),
        layout,
        rep=1,
        outer=0,
        inner=None,
        base_seed=42,
        variants=("primary", "resid"),
    )
    assert len(fold.masks) == 20
    for item in fold.masks:
        assert np.array_equal(item.mask.sum(axis=0), layout.sizes), item.mask_id
        assert coexp_mask_checks(item.mask, layout, sized=True) == {
            "shape": True,
            "sizes_match": True,
            "dense_block_zero": True,
            "assigned_only": True,
        }


def test_modules_are_seed_and_top_abs_neighbours() -> None:
    """Module j = seed + the c_j − 1 largest |ρ|; negative ρ counts; seeds distinct."""
    X = _train_frame(seed=4).to_numpy()
    rho = spearman_correlation(X)
    sizes = np.array([5, 9, 3, 12, 7, 1])
    modules = coexpression_modules(np.abs(rho), sizes, np.random.default_rng(5))
    assert len(set(modules.seeds.tolist())) == sizes.size
    has_negative = False
    for j, g in enumerate(modules.seeds):
        members = np.flatnonzero(modules.mask[:, j])
        assert g in members
        others = np.setdiff1d(members, [g])
        outside = np.setdiff1d(np.arange(40), members)
        if others.size:
            assert np.abs(rho[g, others]).min() >= np.abs(rho[g, outside]).max()
            has_negative |= bool((rho[g, others] < 0).any())
    assert has_negative, "no negatively correlated neighbour in the synthetic data"
    # Seeds: the first K of a permutation of the candidates.
    again = np.random.default_rng(5).permutation(40)[: sizes.size]
    assert modules.seeds.tolist() == again.tolist()


def test_modules_tie_break_lowest_index() -> None:
    """Ties in |ρ| go to the lower row index, whatever the generator."""
    A = np.eye(10)
    A[A == 0] = 0.5
    modules = coexpression_modules(A, [4], np.random.default_rng(0), candidates=[7])
    assert modules.seeds.tolist() == [7]
    assert np.flatnonzero(modules.mask[:, 0]).tolist() == [0, 1, 2, 7]
    # Many ties in a long row: the reference order is (−|ρ|, row index).
    rng = np.random.default_rng(1)
    B = rng.choice([0.1, 0.5, 0.9], size=(300, 300))
    B = np.maximum(B, B.T)
    np.fill_diagonal(B, 1.0)
    sizes = [37, 120, 5, 260]
    modules = coexpression_modules(B, sizes, np.random.default_rng(2))
    for j, g in enumerate(modules.seeds):
        others = np.setdiff1d(np.arange(300), [g])
        ranked = others[np.lexsort((others, -B[g, others]))]
        expected = np.sort(np.r_[g, ranked[: sizes[j] - 1]])
        assert np.flatnonzero(modules.mask[:, j]).tolist() == expected.tolist()


def test_fold_modules_use_abs_spearman() -> None:
    """At the fold level, each module is its seed's top |Spearman ρ| neighbours."""
    frame = _train_frame(seed=14)
    layout, _ = _layout()
    fold = build_fold_coexpression(
        frame, layout, rep=1, outer=0, inner=None, base_seed=42, versions=range(1, 11)
    )
    rho = spearman_correlation(frame.to_numpy()[:, layout.assigned])
    position = {int(row): i for i, row in enumerate(layout.assigned)}
    n_negative = 0
    for item in fold.masks:
        assert item.seeds is not None
        for j, seed_row in enumerate(item.seeds):
            g = position[int(seed_row)]
            members = [position[int(r)] for r in np.flatnonzero(item.mask[:, j])]
            others = np.setdiff1d(members, [g])
            outside = np.setdiff1d(np.arange(layout.n_assigned), members)
            assert g in members
            if others.size:
                assert np.abs(rho[g, others]).min() >= np.abs(rho[g, outside]).max()
                n_negative += int((rho[g, others] < 0).sum())
    assert n_negative > 0, "no negatively correlated module member"


def test_constant_proteins_never_seeds() -> None:
    frame = _train_frame(seed=6)
    frame.iloc[:, 5] = np.float32(0.0)
    layout, _ = _layout()
    fold = build_fold_coexpression(
        frame, layout, rep=1, outer=0, inner=None, base_seed=42, versions=range(1, 21)
    )
    assert fold.n_constant == 1
    for item in fold.masks:
        assert item.seeds is not None and 5 not in item.seeds.tolist()


def test_coexp_rng_depends_on_fold_and_version() -> None:
    def draws(*args: Any) -> list[int]:
        return coexp_rng(*args).permutation(100).tolist()

    base = draws(42, 1, 0, None, 1)
    assert draws(42, 1, 0, None, 1) == base
    for other in (
        (42, 1, 0, None, 2),
        (42, 2, 0, None, 1),
        (42, 1, 1, None, 1),
        (42, 1, 0, 0, 1),
        (43, 1, 0, None, 1),
    ):
        assert draws(*other) != base, other
    # The documented seed sequence.
    expected = np.random.default_rng(
        np.random.SeedSequence([42, COEXP_STREAM, 1, 0, 2, 3])
    ).permutation(100)
    assert draws(42, 1, 0, 1, 3) == expected.tolist()
    # The resid variant draws the same seeds as the primary one.
    layout, _ = _layout()
    fold = build_fold_coexpression(
        _train_frame(),
        layout,
        rep=2,
        outer=3,
        inner=1,
        base_seed=42,
        versions=(1, 2),
        variants=("primary", "resid"),
    )
    for version in (1, 2):
        a = fold.get(coexp_mask_id(version)).seeds
        b = fold.get(coexp_mask_id(version, "resid")).seeds
        assert a is not None and b is not None and np.array_equal(a, b)
    assert not np.array_equal(fold.get("coexp_v01").mask, fold.get("coexp_v02").mask)


def test_mask_ids_and_file_names() -> None:
    assert coexp_mask_id(1) == "coexp_v01"
    assert coexp_mask_id(10) == "coexp_v10"
    assert coexp_mask_id(3, "resid") == "coexp_resid_v03"
    assert coexp_mask_id(None, "hclust") == "coexp_hclust"
    for mask_id in ("coexp_v07", "coexp_resid_v10", "coexp_hclust"):
        variant, version = parse_coexp_mask_id(mask_id)
        assert coexp_mask_id(version, variant) == mask_id
    for bad in ("coexp_v1", "expert_tau1", "coexp_vx1", "coexp_v00"):
        with pytest.raises(ValueError):
            parse_coexp_mask_id(bad)
    assert coexp_file_name(1, 0, None, 1) == "rep1_outer0_v01.npz"
    assert coexp_file_name(3, 4, 2, 10) == "rep3_outer4_inner2_v10.npz"
    assert coexp_file_name(1, 0, 0, 5, "resid") == "rep1_outer0_inner0_resid_v05.npz"
    assert coexp_file_name(5, 1, None, None, "hclust") == "rep5_outer1_hclust.npz"
    with pytest.raises(ValueError):
        coexp_mask_id(None)
    with pytest.raises(ValueError):
        coexp_mask_id(1, "hclust")
    with pytest.raises(ValueError):
        coexp_file_name(0, 0, None, 1)


def test_hierarchical_modules_partition() -> None:
    """Average linkage on 1 − |ρ|: a partition, scipy's clusters, stable order."""
    X = _train_frame(seed=7).to_numpy()
    A = np.abs(spearman_correlation(X))
    mask = hierarchical_modules(A, 3)
    assert mask.shape == (40, 3)
    assert np.all(mask.sum(axis=1) == 1)
    first_rows = [int(np.flatnonzero(mask[:, j])[0]) for j in range(3)]
    assert first_rows == sorted(first_rows)
    distance = 1.0 - A
    np.fill_diagonal(distance, 0.0)
    labels = fcluster(
        linkage(squareform(distance, checks=False), method="average"),
        t=3,
        criterion="maxclust",
    )
    for j in range(3):
        members = np.flatnonzero(mask[:, j])
        assert len(set(labels[members].tolist())) == 1
        assert np.sum(labels == labels[members[0]]) == members.size
    # Three clear blocks: the clusters are the blocks.
    rng = np.random.default_rng(8)
    block = np.repeat(np.arange(3), 6)
    factors = rng.normal(size=(50, 3))
    values = factors[:, block] + 0.2 * rng.normal(size=(50, 18))
    found = hierarchical_modules(np.abs(spearman_correlation(values)), 3)
    assert sorted(found.sum(axis=0).tolist()) == [6, 6, 6]
    assert all(len(set(block[found[:, j]].tolist())) == 1 for j in range(3))

    # Unstructured data, where the linkage method matters: average, not
    # complete or single.
    def partition(labels_or_mask: np.ndarray) -> set[frozenset[int]]:
        if labels_or_mask.ndim == 2:
            cols = labels_or_mask.T
            return {frozenset(np.flatnonzero(c).tolist()) for c in cols}
        return {
            frozenset(np.flatnonzero(labels_or_mask == lab).tolist())
            for lab in np.unique(labels_or_mask)
        }

    noise = np.abs(spearman_correlation(rng.normal(size=(30, 60))))
    condensed = squareform(np.clip(1.0 - noise, 0.0, None), checks=False)
    got = partition(hierarchical_modules(noise, 9))
    by_method = {
        method: partition(
            fcluster(linkage(condensed, method=method), t=9, criterion="maxclust")
        )
        for method in ("average", "complete", "single")
    }
    assert got == by_method["average"]
    assert got != by_method["complete"] and got != by_method["single"]
    with pytest.raises(ValueError, match="symmetric"):
        hierarchical_modules(A + np.triu(np.full_like(A, 1e-3), 1), 3)


def test_resid_variant_removes_train_pc1() -> None:
    frame = _train_frame(seed=9)
    layout, _ = _layout()
    fold = build_fold_coexpression(
        frame,
        layout,
        rep=1,
        outer=2,
        inner=None,
        base_seed=42,
        versions=(1,),
        variants=("resid",),
    )
    pc1 = fit_remove_pc1(frame)
    assert fold.pc1_explained_variance == pytest.approx(pc1.explained_variance_ratio)
    residuals = apply_remove_pc1(frame, pc1).to_numpy()[:, layout.assigned]
    abs_corr = np.abs(spearman_correlation(residuals))
    expected = coexpression_modules(
        abs_corr,
        layout.sizes,
        coexp_rng(42, 1, 2, None, 1),
        candidates=non_constant_columns(frame.to_numpy()[:, layout.assigned]),
    )
    item = fold.get("coexp_resid_v01")
    assert np.array_equal(item.mask[layout.assigned], expected.mask)


def test_module_summary_and_best_match() -> None:
    M = np.zeros((8, 4), dtype=bool)
    M[[0, 1, 2], 0] = True
    M[[2, 3], 1] = True
    M[[0, 1, 2], 2] = True  # duplicate of node 0
    M[[5], 3] = True  # singleton
    s = module_summary(M, n_assigned=7, jaccard_threshold=0.2)
    assert s["n_covered"] == 5 and s["coverage"] == pytest.approx(5 / 7)
    # Pairs: (0,1) 1/4, (0,2) 1, (0,3) 0, (1,2) 1/4, (1,3) 0, (2,3) 0.
    assert s["mean_jaccard"] == pytest.approx((0.25 + 1 + 0.25) / 6)
    assert s["max_jaccard"] == 1.0
    assert s["n_pairs_jaccard_gt"] == 3
    assert s["n_duplicate_modules"] == 1
    assert s["singletons"] == 1
    assert s["memberships_max"] == 3
    ref = np.zeros((8, 2), dtype=bool)
    ref[[0, 1], 0] = True
    ref[[3, 4, 5], 1] = True
    best = best_match_jaccard(M, ref)
    np.testing.assert_allclose(best, [2 / 3, 1 / 4, 2 / 3, 1 / 3])
    with pytest.raises(ValueError):
        module_summary(M, n_assigned=0)


# -----------------------------------------------------------------------------
# Fold level: train only, dense block, cache.
# -----------------------------------------------------------------------------


def test_coexpression_mask_uses_train_only() -> None:
    """Held-out rows cannot change a fold's masks; train rows do."""
    inputs = _fold_inputs()
    rids = inputs.X_log2.index.to_numpy()
    spec = FoldSpec(
        1, 0, None, tuple(int(r) for r in rids[:60]), tuple(int(r) for r in rids[60:])
    )
    layout, _ = _layout()
    all_variants = ("primary", "resid", "hclust")

    def build(inp: FoldInputs) -> Any:
        fm = fold_matrices(inp, spec)
        return fm, build_fold_coexpression(
            fm.X_train,
            layout,
            rep=1,
            outer=0,
            inner=None,
            base_seed=42,
            variants=all_variants,
        )

    fm, fold = build(inputs)
    held_out = inputs.X_log2.copy()
    rng = np.random.default_rng(11)
    held_out.loc[list(spec.eval_rids)] = rng.normal(
        50.0, 9.0, size=(len(spec.eval_rids), held_out.shape[1])
    )
    fm_test, fold_test = build(FoldInputs(held_out, inputs.batch, inputs.input_sha256))
    pd.testing.assert_frame_equal(fm.X_train, fm_test.X_train)
    assert not fm.X_test.equals(fm_test.X_test)
    assert fold.train_sha256 == fold_test.train_sha256
    assert [m.key for m in fold.masks] == [m.key for m in fold_test.masks]
    for a, b in zip(fold.masks, fold_test.masks, strict=True):
        assert np.array_equal(a.mask, b.mask), a.mask_id

    changed = inputs.X_log2.copy()
    train_rows = list(spec.train_rids[:12])
    changed.loc[train_rows] = rng.normal(
        10.0, 3.0, size=(len(train_rows), changed.shape[1])
    )
    fm_train, fold_train = build(FoldInputs(changed, inputs.batch, inputs.input_sha256))
    assert fold_train.train_sha256 != fold.train_sha256
    assert all(
        a.key != b.key for a, b in zip(fold.masks, fold_train.masks, strict=True)
    )
    assert any(
        not np.array_equal(a.mask, b.mask)
        for a, b in zip(fold.masks, fold_train.masks, strict=True)
    )


def test_coexpression_dense_block_fixed() -> None:
    """The dense block is the expert's: empty in every mask, same rows in the AE."""
    layout, expert = _layout()
    fold = build_fold_coexpression(
        _train_frame(seed=12),
        layout,
        rep=1,
        outer=0,
        inner=2,
        base_seed=42,
        variants=("primary", "resid", "hclust"),
    )
    expert_ae = PathwayAutoencoder(expert, layout.unassigned, d_u=2)
    for item in fold.masks:
        degrees = item.mask.sum(axis=1)
        assert not degrees[layout.unassigned].any(), item.mask_id
        connected = np.flatnonzero(degrees)
        assert np.isin(connected, layout.assigned).all(), item.mask_id
        model = PathwayAutoencoder(item.mask, layout.unassigned, d_u=2)
        assert model.unassigned_index.tolist() == layout.unassigned.tolist()
        assert model.unassigned_index.tolist() == expert_ae.unassigned_index.tolist()
        uncovered = np.setdiff1d(layout.assigned, connected)
        assert model.dropped_index.tolist() == uncovered.tolist()
        assert model.n_assigned + model.n_dropped == layout.n_assigned
    with pytest.raises(ValueError, match="same dense block"):
        ExpertLayout.from_mask(expert, layout.unassigned[:-1])


def test_build_rejects_bad_inputs() -> None:
    layout, _ = _layout()
    frame = _train_frame()
    kwargs: dict[str, Any] = {"rep": 1, "outer": 0, "inner": None, "base_seed": 42}
    with pytest.raises(TypeError):
        build_fold_coexpression(frame.to_numpy(), layout, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="float32"):
        build_fold_coexpression(frame.astype(np.float64), layout, **kwargs)
    with pytest.raises(ValueError, match="columns"):
        build_fold_coexpression(frame.iloc[:, :-1], layout, **kwargs)
    bad = frame.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        build_fold_coexpression(bad, layout, **kwargs)
    with pytest.raises(ValueError):
        build_fold_coexpression(frame, layout, **kwargs, versions=())
    with pytest.raises(ValueError):
        build_fold_coexpression(frame, layout, **kwargs, versions=(1, 1))
    with pytest.raises(ValueError):
        build_fold_coexpression(frame, layout, **kwargs, variants=("pca",))
    with pytest.raises(ValueError):
        build_fold_coexpression(frame, layout, rep=0, outer=0, inner=None, base_seed=42)
    with pytest.raises(ValueError, match="distinct seeds"):
        coexpression_modules(np.eye(3), [1, 1, 1, 1], np.random.default_rng(0))
    with pytest.raises(ValueError, match="sizes"):
        coexpression_modules(np.eye(3), [4], np.random.default_rng(0))
    with pytest.raises(ValueError):
        embed_rows(np.ones((2, 1), dtype=bool), [0, 0], 4)


def test_cached_mask_equals_fresh(tmp_path: Path) -> None:
    """The cache returns the built mask; any change of inputs or bytes misses."""
    layout, _ = _layout()
    frame = _train_frame(seed=13)
    kwargs: dict[str, Any] = {"rep": 1, "outer": 1, "inner": 0, "base_seed": 42}
    fold = build_fold_coexpression(
        frame,
        layout,
        **kwargs,
        versions=(1, 2),
        variants=("primary", "resid", "hclust"),
    )
    rows = write_fold_masks(fold, tmp_path)
    write_manifest(rows, tmp_path)
    assert len(read_manifest(tmp_path)) == 5
    for item in fold.masks:
        cached = fold_coexpression_mask(
            frame,
            layout,
            **kwargs,
            version=item.version,
            variant=item.variant,
            cache_dir=tmp_path,
            on_miss="raise",
        )
        fresh = fold_coexpression_mask(
            frame, layout, **kwargs, version=item.version, variant=item.variant
        )
        assert np.array_equal(cached.toarray(), item.mask), item.mask_id
        assert np.array_equal(fresh.toarray(), item.mask), item.mask_id
    # Byte-stable files: a rewrite gives the same sha256.
    again = write_fold_masks(fold, tmp_path)
    assert [r["sha256"] for r in again] == [r["sha256"] for r in rows]

    # Another train matrix: the key misses.
    other = frame.copy()
    other.iloc[0, 0] = np.float32(other.iloc[0, 0] + 1.0)
    with pytest.raises(LookupError, match="key changed"):
        fold_coexpression_mask(
            other, layout, **kwargs, version=1, cache_dir=tmp_path, on_miss="raise"
        )
    built = fold_coexpression_mask(
        other, layout, **kwargs, version=1, cache_dir=tmp_path
    )
    assert built.shape == (layout.n_rows, layout.K)
    # A version not in the cache.
    with pytest.raises(LookupError, match="not in the manifest"):
        fold_coexpression_mask(
            frame, layout, **kwargs, version=3, cache_dir=tmp_path, on_miss="raise"
        )
    # A tampered file.
    target = tmp_path / coexp_file_name(1, 1, 0, 2)
    save_mask_npz(target, ~fold.get("coexp_v02").mask)
    key = coexp_key(
        train_sha256=train_matrix_sha256(frame),
        layout_sha256=layout.sha256,
        rep=1,
        outer=1,
        inner=0,
        version=2,
        variant="primary",
        base_seed=42,
    )
    mask, reason = load_cached_mask(
        tmp_path, key=key, rep=1, outer=1, inner=0, version=2, variant="primary"
    )
    assert mask is None and "sha256" in reason
    rebuilt = fold_coexpression_mask(
        frame, layout, **kwargs, version=2, cache_dir=tmp_path
    )
    assert np.array_equal(rebuilt.toarray(), fold.get("coexp_v02").mask)
    # Merge keeps the other folds' rows.
    other_fold = build_fold_coexpression(
        frame, layout, rep=2, outer=0, inner=None, base_seed=42, versions=(1,)
    )
    write_manifest(write_fold_masks(other_fold, tmp_path), tmp_path)
    manifest = read_manifest(tmp_path)
    assert len(manifest) == 6
    assert manifest["file"].iloc[-1] == "rep2_outer0_v01.npz"
    with pytest.raises(ValueError):
        fold_coexpression_mask(frame, layout, **kwargs, version=1, on_miss="skip")  # type: ignore[arg-type]


# -----------------------------------------------------------------------------
# The script.
# -----------------------------------------------------------------------------


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the script as a module (registered only for this test)."""
    spec = importlib.util.spec_from_file_location("coexpression_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _synthetic_project(root: Path) -> DictConfig:
    """Files of a small project (339 patients, 40 proteins) and its config."""
    rng = np.random.default_rng(21)
    n, p = EXPECTED_COHORT_N, 40
    rids = np.sort(rng.choice(np.arange(700_000, 800_000), size=n, replace=False))
    rid_index = pd.Index(rids.astype(np.int64), name="RID")
    plates = np.array([f"P{i:02d}" for i in range(6)])[rng.integers(0, 6, size=n)]
    factors = rng.normal(size=(n, 3))
    loadings = rng.normal(size=(3, p))
    values = (
        10.0
        + factors @ loadings
        + 0.3 * pd.Series(plates).factorize()[0][:, None]
        + rng.normal(size=(n, p))
    )
    values[rng.random(values.shape) < 0.02] = np.nan
    interim = root / "data" / "interim"
    processed = root / "data" / "processed"
    masks_dir = processed / "masks"
    for d in (interim, masks_dir):
        d.mkdir(parents=True)
    columns = pd.Index([f"S{j:04d}-1" for j in range(p)], name="SeqId")
    pd.DataFrame(values, index=rid_index, columns=columns).to_parquet(
        interim / "somascan_log2.parquet"
    )
    pd.DataFrame({"plate_id": plates}, index=rid_index).to_parquet(
        interim / "batch_metadata.parquet"
    )
    event = rng.integers(0, 2, size=n)
    # Poison: outcome files the script must never open.
    pd.DataFrame(
        {"RID": rids, "event": event, "time_to_event_days": rng.integers(180, 3000, n)}
    ).to_parquet(interim / "cohort.parquet")
    pd.DataFrame({"RID": rids, "age": rng.normal(72, 7, n), "event": event}).to_parquet(
        interim / "covariates_baseline.parquet"
    )
    strat = pd.DataFrame(
        {"event": event, "APOE4_carrier": rng.integers(0, 2, size=n)}, index=rid_index
    )
    splits = make_repeated_splits(strat, _SEEDS, n_outer=5, n_inner=3)
    for rep, folds in splits.items():
        name = "cv_splits.pkl" if rep == 1 else f"cv_splits_rep{rep}.pkl"
        (processed / name).write_bytes(serialize_splits(folds))
    expert, unassigned = _expert(n_rows=p, seed=22)
    np.save(masks_dir / "unassigned_rows.npy", unassigned)
    pd.DataFrame(
        [
            {
                "file": "expert_tau1.npz",
                "sha256": save_mask_npz(masks_dir / "expert_tau1.npz", expert),
            }
        ]
    ).to_csv(masks_dir / "manifest.csv", index=False)

    reports = root / "reports"
    return OmegaConf.create(
        {
            "seed": 42,
            "splits": {
                "n_outer": 5,
                "n_inner": 3,
                "strat": "event_x_apoe4_carrier",
                "repeated": {"seeds": list(_SEEDS), "sha256": None},
            },
            "data": {
                "outputs": {
                    "somascan_log2_parquet": str(interim / "somascan_log2.parquet"),
                    "batch_metadata_parquet": str(interim / "batch_metadata.parquet"),
                    "covariates_parquet": str(interim / "covariates_baseline.parquet"),
                    "cohort_parquet": str(interim / "cohort.parquet"),
                    "cv_splits_pkl": str(processed / "cv_splits.pkl"),
                    "cv_splits_rep_pkl": str(processed / "cv_splits_rep{rep}.pkl"),
                    "fold_cache_dir": str(interim / "folds"),
                    "coexp_dir": str(interim / "coexp"),
                }
            },
            "coexpression": {
                "masks_dir": str(masks_dir),
                "expert_mask": "expert_tau1",
                "n_versions": 3,
                "variants": ["primary", "resid", "hclust"],
                "reps": [1],
                "levels": ["outer", "inner"],
                "use_fold_cache": True,
                "coherence_levels": ["outer"],
                "jaccard_threshold": 0.2,
                "n_workers": 1,
                "blas_threads_per_worker": 1,
                "max_folds": None,
                "cache_dir": str(interim / "coexp"),
                "dominant_axis_table": str(reports / "tables" / "dominant_axis.csv"),
                "table": str(reports / "tables" / "coexpression_masks.csv"),
                "summary_tex": str(
                    reports / "tables" / "coexpression_masks_summary.tex"
                ),
                "log": str(reports / "logs" / "coexpression_masks.txt"),
            },
        }
    )


def test_coexpression_script_reads_no_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script reads the proteome, splits and masks only; reruns are identical."""
    cfg = _synthetic_project(tmp_path)
    script = _load_script(monkeypatch)
    reads: list[Path] = []

    def spy(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(path: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(path, (str, Path)):
                reads.append(Path(str(path)).resolve())
            return original(path, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(pd, "read_parquet", spy(pd.read_parquet))
    monkeypatch.setattr(pd, "read_csv", spy(pd.read_csv))
    monkeypatch.setattr(np, "load", spy(np.load))
    monkeypatch.setattr(sp, "load_npz", spy(sp.load_npz))

    table = script.run(cfg)

    outputs = cfg.data.outputs
    forbidden = {
        Path(outputs.cohort_parquet).resolve(),
        Path(outputs.covariates_parquet).resolve(),
    }
    assert not forbidden & set(reads)
    allowed_files = {
        Path(outputs.somascan_log2_parquet).resolve(),
        Path(outputs.batch_metadata_parquet).resolve(),
    }
    allowed_dirs = [
        Path(cfg.coexpression.masks_dir).resolve(),
        Path(outputs.fold_cache_dir).resolve(),
        Path(outputs.coexp_dir).resolve(),
    ]
    unexpected = [
        r
        for r in set(reads)
        if r not in allowed_files and not any(r.is_relative_to(d) for d in allowed_dirs)
    ]
    assert unexpected == [], f"{len(unexpected)} unexpected files read"

    # 5 outer + 15 inner folds; 3 primary + 3 resid + 1 hclust per fold, plus
    # the expert reference on the 5 outer folds (coherence).
    assert len(table) == 20 * 7 + 5
    sized = table[table["variant"].isin(["primary", "resid"])]
    assert bool(sized["sizes_match"].all())
    masks = table[table["variant"] != "expert"]
    assert bool(masks["dense_block_zero"].all()) and bool(masks["assigned_only"].all())
    assert table.loc[table["level"] == "inner", "coherence_q50"].isna().all()
    assert table.loc[table["level"] == "outer", "coherence_q50"].notna().all()
    manifest = read_manifest(outputs.coexp_dir)
    assert len(manifest) == 20 * 7
    for row in manifest.itertuples():
        assert sha256_file(Path(outputs.coexp_dir) / row.file) == row.sha256
    assert (Path(outputs.coexp_dir) / "rep1_outer0_v01.npz").exists()
    assert (Path(outputs.coexp_dir) / "rep1_outer4_inner2_v03.npz").exists()

    log_path = Path(cfg.coexpression.log)
    log_text = log_path.read_text(encoding="utf-8")
    assert "every mask: MATCH" in log_text
    assert "No previous manifest" in log_text
    tex = Path(cfg.coexpression.summary_tex).read_text(encoding="utf-8")
    assert "Co-expresión (H2)" in tex and "\\end{tabular}" in tex
    table_text = Path(cfg.coexpression.table).read_text(encoding="utf-8")
    # Whole tokens only: a 6-decimal float (0.708919) or a sha256 can contain a
    # RID's digits without being one.
    written = log_text + table_text + tex
    rids = pd.read_parquet(outputs.batch_metadata_parquet).index.astype(str)
    leaked = [
        r for r in rids if re.search(rf"(?<![0-9a-fA-F.]){r}(?![0-9a-fA-F])", written)
    ]
    assert leaked == [], f"{len(leaked)} RIDs written to the outputs"

    # A second run rebuilds byte-identical masks and says so.
    script.run(cfg)
    log_text = log_path.read_text(encoding="utf-8")
    assert "Same key and same sha256 as the previous build: 140" in log_text
    assert "NOT deterministic): 0" in log_text


# -----------------------------------------------------------------------------
# Real data (aggregate table and pathway metadata only).
# -----------------------------------------------------------------------------


@pytest.mark.skipif(not _REAL_TABLE.exists(), reason="co-expression table not written")
def test_real_coexpression_table() -> None:
    """The written table: every fold and version, module sizes equal to the
    expert's and no connection in the dense block."""
    table = pd.read_csv(_REAL_TABLE)
    primary = table[table["variant"] == "primary"]
    assert len(primary) == 100 * 10
    assert set(primary["version"]) == set(range(1, 11))
    assert int((table["variant"] == "resid").sum()) == 1000
    assert int((table["variant"] == "hclust").sum()) == 100
    sized = table[table["variant"].isin(["primary", "resid"])]
    assert sized["sizes_match"].astype(bool).all()
    assert (sized["K"] == 576).all() and (sized["nnz"] == 35_434).all()
    masks = table[table["variant"] != "expert"]
    assert masks["dense_block_zero"].astype(bool).all()
    assert masks["assigned_only"].astype(bool).all()
    assert ((masks["coverage"] > 0) & (masks["coverage"] <= 1)).all()
    expert = table[table["variant"] == "expert"]
    assert len(expert) == 25 and (expert["coverage"] == 1.0).all()
    if (_REAL_MASKS / "manifest.csv").exists():
        layout = read_expert_layout(_REAL_MASKS)
        assert layout.n_assigned == 5305 and layout.unassigned.size == 1700


def test_layout_identity_and_helpers() -> None:
    layout, expert = _layout()
    again = ExpertLayout.from_mask(sp.csr_matrix(expert), layout.unassigned[::-1])
    assert again.sha256 == layout.sha256
    assert layout.K == 5 and layout.n_assigned == 30
    moved = expert.copy()
    row = int(layout.assigned[0])
    col = int(np.flatnonzero(moved[row])[0])
    other_row = int(
        np.flatnonzero(~moved[:, col] & np.isin(np.arange(40), layout.assigned))[0]
    )
    moved[row, col], moved[other_row, col] = False, True
    if moved[row].any():
        assert ExpertLayout.from_mask(moved, layout.unassigned).sha256 == layout.sha256
    full = embed_rows(np.ones((3, 2), dtype=bool), [5, 1, 7], 9)
    assert np.flatnonzero(full[:, 0]).tolist() == [1, 5, 7]
    assert cx.N_VERSIONS == 10 and cx.TUNING_VERSION == 1
