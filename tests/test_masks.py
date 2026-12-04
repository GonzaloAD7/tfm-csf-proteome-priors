"""Tests of the expert mask dedup and the control masks (ADR-0020, ADR-0021).

Unit tests use small synthetic masks. One integration test re-reads the real
``data/processed/masks/`` artifacts (metadata only) and auto-skips when they
are absent, so the suite runs on a fresh clone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tfm.data.masks import (
    compare_to_reference,
    curveball_randomize,
    dedup_mask,
    degree_strata,
    gram_matrix,
    jaccard_pairs,
    mask_summary,
    permute_mask_within_strata,
    save_mask_npz,
    sha256_file,
    stratified_row_permutation,
)
from tfm.data.pathways import UNASSIGNED_NODE_ID

_MASKS_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "masks"

# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


def _mask_from_sets(n_rows: int, columns: list[set[int]]) -> np.ndarray:
    """Boolean mask whose column j holds the rows in ``columns[j]``."""
    M = np.zeros((n_rows, len(columns)), dtype=bool)
    for j, rows in enumerate(columns):
        M[sorted(rows), j] = True
    return M


def _with_unassigned(
    M: np.ndarray, ids: list[str], sources: list[str]
) -> tuple[np.ndarray, pd.DataFrame]:
    """Append the ADR-0005 ``unassigned`` column and build the metadata."""
    unassigned = ~M.any(axis=1)
    full = np.column_stack([M, unassigned]).astype(np.int8)
    meta = pd.DataFrame(
        {
            "name": [f"name of {i}" for i in ids] + ["Unassigned"],
            "source_db": [*sources, "unassigned"],
        },
        index=pd.Index([*ids, UNASSIGNED_NODE_ID], name="pathway_id"),
    )
    return full, meta


@pytest.fixture
def toy_mask() -> tuple[np.ndarray, pd.DataFrame]:
    """Five pathways over 20 proteins; rows 16–19 have no pathway.

    * ``P0`` = 0–9 and ``P1`` = 0–9: exact duplicates (P1 is dropped, P0 is
      visited first on the stable size order).
    * ``P2`` = 0–4: nested in P0.
    * ``P3`` = 10–15: disjoint from the rest.
    * ``P4`` = 8–12: overlaps P0 by 2/5 and P3 by 3/5; kept at τ = 1.
    """
    sets = [set(range(10)), set(range(10)), set(range(5)), set(range(10, 16))]
    sets.append(set(range(8, 13)))
    M = _mask_from_sets(20, sets)
    ids = ["P0", "P1", "P2", "P3", "P4"]
    return _with_unassigned(M, ids, ["KEGG", "KEGG", "Reactome", "Reactome", "KEGG"])


def _random_nested_mask(
    seed: int, n_rows: int = 120, n_cols: int = 40
) -> tuple[np.ndarray, pd.DataFrame]:
    """Random mask with planted duplicates and nested pathways."""
    rng = np.random.default_rng(seed)
    sets: list[set[int]] = []
    for _ in range(n_cols // 2):
        size = int(rng.integers(5, 30))
        sets.append(set(rng.choice(n_rows - 10, size=size, replace=False).tolist()))
    for _ in range(n_cols - n_cols // 2):
        parent = sets[int(rng.integers(len(sets)))]
        k = int(rng.integers(3, len(parent) + 1))
        sets.append(set(rng.choice(sorted(parent), size=k, replace=False).tolist()))
    M = _mask_from_sets(n_rows, sets)
    ids = [f"P{j}" for j in range(n_cols)]
    sources = ["KEGG" if j % 2 else "Reactome" for j in range(n_cols)]
    return _with_unassigned(M, ids, sources)


def _structured_mask(seed: int = 0) -> np.ndarray:
    """Mask with a spread of protein degrees for strata and controls."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = 300, 30
    M = np.zeros((n_rows, n_cols), dtype=bool)
    for i in range(250):  # rows 250–299 stay unassigned
        degree = min(int(rng.geometric(0.35)), n_cols)
        M[i, rng.choice(n_cols, size=degree, replace=False)] = True
    return M


# -----------------------------------------------------------------------------
# Dedup.
# -----------------------------------------------------------------------------


def test_dedup_removes_duplicates_and_nested(toy_mask) -> None:
    M, meta = toy_mask
    result = dedup_mask(sparse.csr_matrix(M), meta, tau=1.0)

    assert result.nodes["pathway_id"].tolist() == ["P0", "P3", "P4"]
    assert result.kept.tolist() == [0, 3, 4]
    assert result.mask.shape == (20, 3)
    np.testing.assert_array_equal(result.mask, M[:, [0, 3, 4]].astype(bool))
    assert UNASSIGNED_NODE_ID not in result.nodes["pathway_id"].tolist()
    aliases = dict(
        zip(result.aliases["dropped_id"], result.aliases["keeper_id"], strict=True)
    )
    assert aliases == {"P1": "P0", "P2": "P0"}
    assert result.summary["K"] == 3
    assert result.summary["K_KEGG"] == 2
    assert result.summary["K_Reactome"] == 1

    # A lower threshold also merges the partial overlap of P4 with P3 (3/5).
    loose = dedup_mask(M, meta, tau=0.6)
    assert loose.nodes["pathway_id"].tolist() == ["P0", "P3"]

    # Reverse order keeps the specific pathways: P0 contains P2 but is kept
    # because proteins 5–7 would lose their only node.
    reverse = dedup_mask(M, meta, tau=1.0, order="smallest_first")
    assert set(reverse.nodes["pathway_id"]) == {"P0", "P2", "P3", "P4"}
    # P1 has overlap 1 with both P2 and P0; the tie goes to the higher
    # Jaccard, its exact duplicate P0.
    assert reverse.aliases.set_index("dropped_id")["keeper_id"].to_dict() == {
        "P1": "P0"
    }


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_dedup_preserves_coverage(seed: int) -> None:
    M, meta = _random_nested_mask(seed)
    covered_input = M[:, :-1].any(axis=1)

    for tau, order in [(1.0, "largest_first"), (1.0, "smallest_first")]:
        result = dedup_mask(M, meta, tau=tau, order=order)
        np.testing.assert_array_equal(result.mask.any(axis=1), covered_input)
        assert result.summary["covered_kept"] == int(covered_input.sum())

    # Smallest-first never drops coverage, even with a loose threshold.
    for tau in (0.3, 0.5, 0.8):
        result = dedup_mask(M, meta, tau=tau, order="smallest_first")
        np.testing.assert_array_equal(result.mask.any(axis=1), covered_input)

    # τ = 1 removes every nested pathway: no kept node inside another.
    strict = dedup_mask(M, meta, tau=1.0)
    gram = gram_matrix(strict.mask)
    sizes = np.diag(gram)
    nested = (gram == np.minimum(sizes[:, None], sizes[None, :])) & ~np.eye(
        len(sizes), dtype=bool
    )
    assert not nested.any()


@pytest.mark.parametrize("order", ["largest_first", "smallest_first"])
@pytest.mark.parametrize("tau", [1.0, 0.7])
def test_dedup_aliases_complete(order: str, tau: float) -> None:
    M, meta = _random_nested_mask(7)
    result = dedup_mask(M, meta, tau=tau, order=order)  # type: ignore[arg-type]
    kept_ids = set(result.nodes["pathway_id"])
    dropped_ids = set(result.aliases["dropped_id"])
    all_ids = set(meta.index) - {UNASSIGNED_NODE_ID}

    assert kept_ids.isdisjoint(dropped_ids)
    assert kept_ids | dropped_ids == all_ids
    assert result.aliases["dropped_id"].is_unique
    assert set(result.aliases["keeper_id"]) <= kept_ids
    assert (result.aliases["overlap"] >= tau).all()
    assert result.summary["n_dropped"] == len(dropped_ids)

    # The node table lists the same aliases, grouped by keeper.
    from_nodes = {
        alias: keeper
        for keeper, aliases in zip(
            result.nodes["pathway_id"], result.nodes["aliases"], strict=True
        )
        for alias in aliases
    }
    from_table = dict(
        zip(result.aliases["dropped_id"], result.aliases["keeper_id"], strict=True)
    )
    assert from_nodes == from_table

    # The recorded overlap is the true overlap coefficient with the keeper.
    col = {pid: j for j, pid in enumerate(meta.index)}
    for row in result.aliases.itertuples():
        a, b = M[:, col[row.dropped_id]] > 0, M[:, col[row.keeper_id]] > 0
        expected = (a & b).sum() / min(a.sum(), b.sum())
        assert row.overlap == pytest.approx(expected)


def test_dedup_rejects_bad_arguments(toy_mask) -> None:
    M, meta = toy_mask
    with pytest.raises(ValueError, match="tau"):
        dedup_mask(M, meta, tau=0.0)
    with pytest.raises(ValueError, match="order"):
        dedup_mask(M, meta, order="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="columns"):
        dedup_mask(M[:, :-1], meta)


# -----------------------------------------------------------------------------
# Strata and permutation.
# -----------------------------------------------------------------------------


def test_strata_min_size() -> None:
    M = _structured_mask()
    degrees = M.sum(axis=1)
    assigned = np.flatnonzero(degrees > 0)

    for min_size in (1, 10, 40, 200):
        strata = degree_strata(degrees, min_size)
        flat = np.concatenate(strata)
        np.testing.assert_array_equal(np.sort(flat), assigned)
        assert all(s.size >= min_size for s in strata)
        # Consecutive, non-overlapping degree ranges in ascending order.
        ranges = [(degrees[s].min(), degrees[s].max()) for s in strata]
        for (_, hi), (lo, _) in zip(ranges[:-1], ranges[1:], strict=True):
            assert hi < lo

    exact = degree_strata(degrees, 1)
    assert len(exact) == np.unique(degrees[assigned]).size
    assert all(np.unique(degrees[s]).size == 1 for s in exact)

    uniform = degree_strata(degrees, None)
    assert len(uniform) == 1
    np.testing.assert_array_equal(uniform[0], assigned)

    # Leftovers join the last stratum: counts 5, 4, 1 with min_size 4.
    toy = np.array([0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3])
    strata = degree_strata(toy, 4)
    assert [sorted(set(toy[s].tolist())) for s in strata] == [[1], [2, 3]]
    # Too few proteins for one stratum: everything in a single stratum.
    assert len(degree_strata(toy, 50)) == 1
    assert degree_strata(np.zeros(4, dtype=int), 3) == []


@pytest.mark.parametrize("min_size", [1, 20, 200, None])
def test_permutation_preserves_overlaps(min_size: int | None) -> None:
    M = _structured_mask()
    strata = degree_strata(M.sum(axis=1), min_size)
    permuted = permute_mask_within_strata(M, strata, np.random.default_rng(11))

    np.testing.assert_array_equal(gram_matrix(permuted), gram_matrix(M))
    np.testing.assert_array_equal(permuted.sum(axis=0), M.sum(axis=0))
    np.testing.assert_array_equal(np.sort(permuted.sum(axis=1)), np.sort(M.sum(axis=1)))
    assert compare_to_reference(M, permuted)["gram_equal"] == 1.0


def test_permutation_moves_only_within_strata() -> None:
    M = _structured_mask()
    degrees = M.sum(axis=1)
    strata = degree_strata(degrees, 40)
    perm = stratified_row_permutation(M.shape[0], strata, np.random.default_rng(5))
    permuted = permute_mask_within_strata(M, strata, np.random.default_rng(5))

    np.testing.assert_array_equal(permuted, M[perm])
    np.testing.assert_array_equal(np.sort(perm), np.arange(M.shape[0]))
    for idx in strata:
        assert set(perm[idx].tolist()) == set(idx.tolist())
        lo, hi = degrees[idx].min(), degrees[idx].max()
        new_degrees = permuted[idx].sum(axis=1)
        assert new_degrees.min() >= lo and new_degrees.max() <= hi
    unassigned = np.flatnonzero(degrees == 0)
    np.testing.assert_array_equal(perm[unassigned], unassigned)
    assert not permuted[unassigned].any()
    assert (perm != np.arange(M.shape[0])).any()

    overlapping = [np.array([0, 1]), np.array([1, 2])]
    with pytest.raises(ValueError, match="disjoint"):
        stratified_row_permutation(10, overlapping, np.random.default_rng(0))


def test_permutation_reproducible() -> None:
    M = _structured_mask()
    strata = degree_strata(M.sum(axis=1), 40)
    a = permute_mask_within_strata(M, strata, np.random.default_rng(1))
    b = permute_mask_within_strata(M, strata, np.random.default_rng(1))
    c = permute_mask_within_strata(M, strata, np.random.default_rng(2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


# -----------------------------------------------------------------------------
# Curveball.
# -----------------------------------------------------------------------------


def test_curveball_preserves_margins() -> None:
    M = _structured_mask()
    randomized, log = curveball_randomize(M, np.random.default_rng(3), 2000)

    np.testing.assert_array_equal(randomized.sum(axis=0), M.sum(axis=0))
    np.testing.assert_array_equal(randomized.sum(axis=1), M.sum(axis=1))
    assert randomized.dtype == np.bool_
    assert log.n_steps == 2000
    assert compare_to_reference(M, randomized)["mean_abs_degree_change"] == 0.0

    again, _ = curveball_randomize(M, np.random.default_rng(3), 2000)
    np.testing.assert_array_equal(randomized, again)


def test_curveball_changes_edges() -> None:
    M = _structured_mask()
    randomized, log = curveball_randomize(
        M, np.random.default_rng(4), 3000, log_every=500
    )
    kept = compare_to_reference(M, randomized)["frac_kept"]

    assert not np.array_equal(randomized, M)
    assert kept < 0.5
    assert [step for step, _ in log.trace] == [500, 1000, 1500, 2000, 2500, 3000]
    assert log.trace[-1][1] == pytest.approx(kept)
    # Unlike a row permutation, Curveball changes the node overlaps.
    assert not np.array_equal(gram_matrix(randomized), gram_matrix(M))


def test_curveball_counts_failed_swaps() -> None:
    # Identical nodes: every pool is empty, nothing can move.
    same = _mask_from_sets(10, [{0, 1, 2}, {0, 1, 2}, {0, 1, 2}])
    out, log = curveball_randomize(same, np.random.default_rng(0), 250, log_every=50)
    np.testing.assert_array_equal(out, same)
    assert log.n_steps == 250
    assert log.n_failed == 250
    assert log.n_empty_pool == 250
    assert len(log.trace) == 5

    # Nested nodes: one private set is empty, so the step fails but the pool
    # is not empty.
    nested = _mask_from_sets(10, [{0, 1, 2, 3}, {0, 1}])
    out, log = curveball_randomize(nested, np.random.default_rng(0), 100)
    np.testing.assert_array_equal(out, nested)
    assert log.n_failed == 100
    assert log.n_empty_pool == 0

    # Mixed: failed steps are counted, not skipped, so n_steps is exact.
    mixed = _mask_from_sets(12, [{0, 1, 2}, {0, 1, 2}, {3, 4, 5}, {6, 7, 8}])
    out, log = curveball_randomize(mixed, np.random.default_rng(1), 600)
    assert log.n_steps == 600
    assert 0 < log.n_failed < 600
    np.testing.assert_array_equal(out.sum(axis=0), mixed.sum(axis=0))


# -----------------------------------------------------------------------------
# Summaries and persistence.
# -----------------------------------------------------------------------------


def test_mask_summary_counts() -> None:
    M = _mask_from_sets(8, [{0, 1, 2, 3}, {0, 1, 2}, {5, 6}])
    summary = mask_summary(M, jaccard_threshold=0.2)
    assert summary["K"] == 3
    assert summary["nnz"] == 9
    assert summary["covered_proteins"] == 6
    assert summary["size_median"] == 3
    assert summary["n_pairs_jaccard_gt"] == 1  # {0..3} vs {0..2}: 0.75
    np.testing.assert_array_equal(jaccard_pairs(M, 0.2), [[0, 1]])


def test_save_mask_npz_deterministic(tmp_path: Path) -> None:
    M = _structured_mask()
    sha_a = save_mask_npz(tmp_path / "a.npz", M)
    sha_b = save_mask_npz(tmp_path / "b.npz", sparse.csr_matrix(M))
    assert sha_a == sha_b == sha256_file(tmp_path / "a.npz")

    loaded = sparse.load_npz(tmp_path / "a.npz")
    assert loaded.dtype == np.bool_
    assert loaded.format == "csr"
    np.testing.assert_array_equal(loaded.toarray(), M)


# -----------------------------------------------------------------------------
# Integration (real artifacts; metadata only).
# -----------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_MASKS_DIR / "manifest.csv").exists(),
    reason="data/processed/masks/ not built (run scripts/05_build_masks.py)",
)
def test_real_masks_match_expected() -> None:
    expert = sparse.load_npz(_MASKS_DIR / "expert_tau1.npz")
    unassigned = np.load(_MASKS_DIR / "unassigned_rows.npy")
    nodes = pd.read_parquet(_MASKS_DIR / "expert_tau1_nodes.parquet")
    manifest = pd.read_csv(_MASKS_DIR / "manifest.csv")

    assert expert.shape == (7005, 576)
    assert expert.dtype == np.bool_
    assert expert.nnz == 35434
    assert len(nodes) == 576
    assert unassigned.size == 1700
    degrees = np.asarray(expert.sum(axis=1)).ravel()
    np.testing.assert_array_equal(np.flatnonzero(degrees == 0), unassigned)

    counts = manifest["kind"].value_counts()
    assert counts["perm"] == 999
    for kind in ("perm_strict", "perm_uniform", "curveball"):
        assert counts[kind] == 30

    first = manifest.loc[manifest["file"] == "perm_s0001.npz"].iloc[0]
    assert sha256_file(_MASKS_DIR / "perm_s0001.npz") == first["sha256"]
    permuted = sparse.load_npz(_MASKS_DIR / "perm_s0001.npz")
    np.testing.assert_array_equal(gram_matrix(permuted), gram_matrix(expert))
