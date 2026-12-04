"""Expert mask, structure-preserving and data-derived controls.

Implements ADR-0020 (overlap-coefficient dedup of the pathway mask of
:mod:`tfm.data.pathways`) and the controls of ADR-0021: row permutation within
degree strata and Curveball, which use metadata only and are built once,
outside the folds, and the co-expression modules, which use patient data and
are therefore built inside every outer and inner fold from the train matrix
alone (no leakage). Every function here is a
pure transformation of its arguments: the co-expression functions receive a
train-fold matrix and never see a held-out row. The per-fold construction,
seeding and cache of the co-expression masks live in
:mod:`tfm.data.coexpression`.

Conventions:

* A mask is a boolean matrix of shape ``(n_proteins, K)``: rows are aptamers
  in the column order of ``somascan_log2.parquet``, columns are latent nodes.
* The *degree* of a protein is its row sum (number of nodes it belongs to);
  the *size* of a node is its column sum.
* Proteins with degree 0 are the unassigned block of ADR-0020: they keep an
  all-zero row in every mask and never move.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from tfm.data.pathways import UNASSIGNED_NODE_ID

BoolMatrix = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
DedupOrder = Literal["largest_first", "smallest_first"]

_DEDUP_ORDERS: tuple[str, ...] = ("largest_first", "smallest_first")
# Fixed ZIP timestamp (the earliest the format allows) so that saving the same
# mask twice gives byte-identical ``.npz`` files and stable sha256 values.
_ZIP_EPOCH: tuple[int, int, int, int, int, int] = (1980, 1, 1, 0, 0, 0)
_QUANTILES: tuple[tuple[str, float], ...] = (
    ("min", 0.0),
    ("q25", 0.25),
    ("median", 0.5),
    ("q75", 0.75),
    ("max", 1.0),
)


# -----------------------------------------------------------------------------
# Result containers.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DedupResult:
    """Output of :func:`dedup_mask`.

    Attributes:
        kept: Column indices of the kept pathways in the *input* mask, sorted
            ascending, so the deduplicated mask keeps the input column order.
        mask: Deduplicated boolean mask, ``input[:, kept]`` after
            binarization, shape ``(n_proteins, K)``.
        nodes: One row per kept node, in mask column order, with columns
            ``pathway_id``, ``name``, ``source_db``, ``size`` and ``aliases``
            (list of the pathway ids absorbed by the node).
        aliases: Alias table, one row per dropped pathway, with columns
            ``dropped_id``, ``keeper_id``, ``overlap`` (overlap coefficient
            with the keeper), ``dropped_size`` and ``keeper_size``.
        summary: Headline numbers: ``tau``, ``order``, ``n_input``, ``K``, ``K``
            per source database (``K_<source>``), ``n_dropped``,
            ``covered_input``, ``covered_kept``, ``nnz``, ``median_size`` and
            ``mean_degree`` (mean pathways per covered protein).
    """

    kept: IntArray
    mask: BoolMatrix
    nodes: pd.DataFrame
    aliases: pd.DataFrame
    summary: dict[str, Any]


@dataclass(frozen=True)
class CurveballLog:
    """Bookkeeping of :func:`curveball_randomize`.

    Attributes:
        n_steps: Steps performed, failed ones included (Carstens 2015).
        n_failed: Steps in which no protein could change node because one of
            the two nodes had no protein outside the other.
        n_empty_pool: Subset of ``n_failed`` in which both private sets were
            empty (the two nodes held identical protein sets).
        trace: ``(step, fraction of input connections kept)`` every
            ``log_every`` steps; the mixing diagnostic.
    """

    n_steps: int
    n_failed: int
    n_empty_pool: int
    trace: list[tuple[int, float]] = field(default_factory=list)


@dataclass(frozen=True)
class CoexpModules:
    """Output of :func:`coexpression_modules`.

    Attributes:
        mask: Boolean ``(n_proteins, K)``; column ``j`` is the module of node
            ``j``, with exactly ``sizes[j]`` proteins.
        seeds: ``(K,)`` row index of the seed protein of each module (always a
            member of its own module; distinct across modules).
    """

    mask: BoolMatrix
    seeds: IntArray


# -----------------------------------------------------------------------------
# Small helpers.
# -----------------------------------------------------------------------------


def to_bool_mask(M: Any) -> BoolMatrix:
    """Return ``M > 0`` as a dense C-contiguous boolean array.

    Args:
        M: Dense array or scipy sparse matrix/array of shape
            ``(n_proteins, K)``.

    Returns:
        Boolean array with the same shape.

    Raises:
        ValueError: If ``M`` is not two-dimensional.
    """
    dense = M.toarray() if sparse.issparse(M) else np.asarray(M)
    if dense.ndim != 2:
        raise ValueError(f"A mask must be 2-D; got shape {dense.shape}.")
    return np.ascontiguousarray(dense > 0)


def gram_matrix(M: Any) -> IntArray:
    """Return ``MᵀM``: node sizes on the diagonal, pairwise overlaps off it.

    Args:
        M: Mask of shape ``(n_proteins, K)``, dense or sparse.

    Returns:
        Integer array of shape ``(K, K)``.
    """
    S = sparse.csc_matrix(to_bool_mask(M)).astype(np.int64)
    gram: IntArray = np.asarray((S.T @ S).toarray(), dtype=np.int64)
    return gram


def node_sizes(M: Any) -> IntArray:
    """Column sums of the binarized mask."""
    sizes: IntArray = to_bool_mask(M).sum(axis=0).astype(np.int64)
    return sizes


def protein_degrees(M: Any) -> IntArray:
    """Row sums of the binarized mask (number of nodes per protein)."""
    degrees: IntArray = to_bool_mask(M).sum(axis=1).astype(np.int64)
    return degrees


def _quantiles(values: npt.NDArray[Any], prefix: str) -> dict[str, float]:
    """Quantile summary used by :func:`mask_summary`."""
    if values.size == 0:
        return {f"{prefix}_{name}": float("nan") for name, _ in _QUANTILES}
    return {f"{prefix}_{name}": float(np.quantile(values, q)) for name, q in _QUANTILES}


def jaccard_matrix(M: Any) -> npt.NDArray[np.float64]:
    """Pairwise Jaccard index between the nodes of a mask.

    Args:
        M: Mask of shape ``(n_proteins, K)``.

    Returns:
        Array of shape ``(K, K)``; the diagonal is 1 for non-empty nodes and
        a pair of empty nodes has Jaccard 0.
    """
    gram = gram_matrix(M).astype(np.float64)
    sizes = np.diag(gram)
    union = sizes[:, None] + sizes[None, :] - gram
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, gram / union, 0.0)
    return np.asarray(jac, dtype=np.float64)


def jaccard_pairs(M: Any, threshold: float) -> IntArray:
    """Node pairs ``(a, b)`` with ``a < b`` and Jaccard strictly above a threshold.

    Args:
        M: Mask of shape ``(n_proteins, K)``.
        threshold: Jaccard threshold (strict inequality).

    Returns:
        Integer array of shape ``(n_pairs, 2)``.
    """
    jac = jaccard_matrix(M)
    a, b = np.nonzero(np.triu(jac > threshold, k=1))
    pairs: IntArray = np.column_stack([a, b]).astype(np.int64)
    return pairs


# -----------------------------------------------------------------------------
# Dedup (ADR-0020).
# -----------------------------------------------------------------------------


def dedup_mask(
    M: Any,
    meta: pd.DataFrame,
    tau: float = 1.0,
    order: DedupOrder = "largest_first",
) -> DedupResult:
    """Deduplicate pathways by overlap coefficient (ADR-0020).

    The overlap coefficient of two pathways is
    ``O(a, b) = |a ∩ b| / min(|a|, |b|)``. Pathways are visited by size
    (``largest_first``: descending; ``smallest_first``: ascending), with ties
    broken by input column order. A visited pathway is compared with the
    pathways already kept:

    * ``largest_first`` drops it if ``O ≥ tau`` with any kept pathway.
    * ``smallest_first`` drops it if ``O ≥ tau`` with a kept pathway **and**
      every one of its proteins is already covered by kept pathways, so
      coverage never drops (ADR-0020 item 5).

    The keeper recorded as alias target is the kept pathway with the largest
    overlap; ties go to the largest Jaccard index (the most similar keeper,
    e.g. the smallest container of a nested pathway) and then to the one kept
    first. The keeper only labels the alias: it never changes which pathways
    are kept. The ``unassigned`` column of ADR-0005 is excluded before the
    dedup and never appears in the output.

    Args:
        M: Pathway mask of shape ``(n_proteins, n_columns)``, dense or
            sparse; binarized with ``> 0``.
        meta: Pathway metadata indexed by ``pathway_id`` in mask column order,
            with at least the columns ``name`` and ``source_db``.
        tau: Overlap threshold in ``(0, 1]``; ``1.0`` removes exact duplicates
            and nested pathways only.
        order: Visiting order, ``"largest_first"`` (primary) or
            ``"smallest_first"`` (exploratory reverse).

    Returns:
        A :class:`DedupResult`.

    Raises:
        ValueError: On a shape/metadata mismatch, missing metadata columns, an
            invalid ``tau`` or ``order``, or an empty pathway column.
    """
    if order not in _DEDUP_ORDERS:
        raise ValueError(f"order must be one of {_DEDUP_ORDERS}; got {order!r}.")
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must lie in (0, 1]; got {tau}.")
    for col in ("name", "source_db"):
        if col not in meta.columns:
            raise ValueError(f"meta is missing required column {col!r}.")

    full = to_bool_mask(M)
    if full.shape[1] != len(meta):
        raise ValueError(
            f"Mask has {full.shape[1]} columns but meta has {len(meta)} rows."
        )
    if not meta.index.is_unique:
        raise ValueError("meta index (pathway_id) must be unique.")

    is_pathway = np.asarray(meta.index.astype(str) != UNASSIGNED_NODE_ID)
    cols = np.flatnonzero(is_pathway).astype(np.int64)
    pathway_ids = meta.index.astype(str).to_numpy()[cols]
    Mb = full[:, cols]
    sizes = Mb.sum(axis=0).astype(np.int64)
    if np.any(sizes == 0):
        empty = pathway_ids[sizes == 0][:5].tolist()
        raise ValueError(f"Empty pathway columns cannot be deduplicated: {empty}.")
    gram = gram_matrix(Mb)

    sort_key = -sizes if order == "largest_first" else sizes
    visit = np.argsort(sort_key, kind="stable")

    kept_local: list[int] = []
    covered = np.zeros(Mb.shape[0], dtype=bool)
    alias_rows: list[dict[str, Any]] = []
    for j_raw in visit:
        j = int(j_raw)
        if kept_local:
            kept_arr = np.asarray(kept_local, dtype=np.int64)
            denom = np.minimum(sizes[j], sizes[kept_arr])
            overlap = gram[j, kept_arr] / denom
            if np.any(overlap >= tau):
                coverage_safe = order == "largest_first" or bool(
                    covered[Mb[:, j]].all()
                )
                if coverage_safe:
                    # Highest overlap; among ties, highest Jaccard (the most
                    # similar keeper); then the one kept first.
                    inter = gram[j, kept_arr]
                    jaccard = inter / (sizes[j] + sizes[kept_arr] - inter)
                    best = int(np.lexsort((-jaccard, -overlap))[0])
                    keeper = int(kept_arr[best])
                    alias_rows.append(
                        {
                            "dropped_id": str(pathway_ids[j]),
                            "keeper_id": str(pathway_ids[keeper]),
                            "overlap": float(overlap[best]),
                            "dropped_size": int(sizes[j]),
                            "keeper_size": int(sizes[keeper]),
                        }
                    )
                    continue
        kept_local.append(j)
        covered |= Mb[:, j]

    kept_sorted = np.sort(np.asarray(kept_local, dtype=np.int64))
    kept: IntArray = cols[kept_sorted]
    mask = np.ascontiguousarray(Mb[:, kept_sorted])

    aliases = pd.DataFrame(
        alias_rows,
        columns=["dropped_id", "keeper_id", "overlap", "dropped_size", "keeper_size"],
    )
    alias_lists: dict[str, list[str]] = {}
    for dropped, keeper_id in zip(
        aliases["dropped_id"], aliases["keeper_id"], strict=True
    ):
        alias_lists.setdefault(str(keeper_id), []).append(str(dropped))

    kept_meta = meta.iloc[kept]
    kept_ids = kept_meta.index.astype(str).tolist()
    nodes = pd.DataFrame(
        {
            "pathway_id": kept_ids,
            "name": kept_meta["name"].astype(str).to_numpy(),
            "source_db": kept_meta["source_db"].astype(str).to_numpy(),
            "size": mask.sum(axis=0).astype(np.int64),
            "aliases": [sorted(alias_lists.get(pid, [])) for pid in kept_ids],
        }
    )

    degrees = mask.sum(axis=1)
    covered_rows = degrees > 0
    summary: dict[str, Any] = {
        "tau": float(tau),
        "order": order,
        "n_input": int(cols.size),
        "K": int(kept.size),
    }
    for source, count in nodes["source_db"].value_counts().sort_index().items():
        summary[f"K_{source}"] = int(count)
    summary.update(
        {
            "n_dropped": int(len(aliases)),
            "covered_input": int((Mb.sum(axis=1) > 0).sum()),
            "covered_kept": int(covered_rows.sum()),
            "nnz": int(mask.sum()),
            "median_size": float(np.median(nodes["size"])),
            "mean_degree": (
                float(degrees[covered_rows].mean()) if covered_rows.any() else 0.0
            ),
        }
    )
    return DedupResult(
        kept=kept, mask=mask, nodes=nodes, aliases=aliases, summary=summary
    )


# -----------------------------------------------------------------------------
# Degree strata and row permutation (ADR-0021 § 1–2).
# -----------------------------------------------------------------------------


def degree_strata(degrees: npt.ArrayLike, min_size: int | None) -> list[IntArray]:
    """Group the assigned proteins into strata of consecutive degrees.

    Distinct degrees are walked in ascending order and accumulated until the
    current stratum holds at least ``min_size`` proteins; then a new stratum
    starts. Leftover degrees that never reach ``min_size`` join the last
    stratum (or form the only stratum if none closed). Proteins with degree 0
    belong to no stratum, so they never move.

    Args:
        degrees: Degree of every protein (row sums of the mask), shape
            ``(n_proteins,)``.
        min_size: Minimum proteins per stratum. ``1`` gives one stratum per
            distinct degree (strict control); ``None`` gives a single stratum
            with every assigned protein (uniform control).

    Returns:
        One sorted array of row indices per stratum, ordered by degree.

    Raises:
        ValueError: If ``degrees`` is not 1-D, has negative values, or
            ``min_size < 1``.
    """
    deg = np.asarray(degrees)
    if deg.ndim != 1:
        raise ValueError(f"degrees must be 1-D; got shape {deg.shape}.")
    if np.any(deg < 0):
        raise ValueError("degrees must be non-negative.")
    if min_size is not None and min_size < 1:
        raise ValueError(f"min_size must be >= 1 or None; got {min_size}.")

    assigned = np.flatnonzero(deg >= 1).astype(np.int64)
    if assigned.size == 0:
        return []
    if min_size is None:
        return [assigned]

    distinct, counts = np.unique(deg[assigned], return_counts=True)
    groups: list[list[int]] = []
    current: list[int] = []
    n_current = 0
    for d, c in zip(distinct.tolist(), counts.tolist(), strict=True):
        current.append(int(d))
        n_current += int(c)
        if n_current >= min_size:
            groups.append(current)
            current, n_current = [], 0
    if current:
        if groups:
            groups[-1].extend(current)
        else:
            groups.append(current)

    return [np.flatnonzero(np.isin(deg, group)).astype(np.int64) for group in groups]


def stratified_row_permutation(
    n_rows: int, strata: list[IntArray], rng: np.random.Generator
) -> IntArray:
    """Row permutation that shuffles indices only inside each stratum.

    ``perm[idx] = rng.permutation(idx)`` for every stratum ``idx``, in the
    order given; rows outside every stratum map to themselves.

    Args:
        n_rows: Number of mask rows.
        strata: Disjoint arrays of row indices, e.g. from
            :func:`degree_strata`.
        rng: NumPy generator, ``np.random.default_rng(seed)``.

    Returns:
        Permutation array of length ``n_rows``.

    Raises:
        ValueError: If the strata overlap or hold indices out of range.
    """
    flat = np.concatenate(strata) if strata else np.empty(0, dtype=np.int64)
    if flat.size and (flat.min() < 0 or flat.max() >= n_rows):
        raise ValueError("Stratum indices out of range.")
    if np.unique(flat).size != flat.size:
        raise ValueError("Strata must be disjoint.")
    perm: IntArray = np.arange(n_rows, dtype=np.int64)
    for idx in strata:
        perm[idx] = rng.permutation(idx)
    return perm


def permute_mask_within_strata(
    M: Any, strata: list[IntArray], rng: np.random.Generator
) -> BoolMatrix:
    """Permute the rows of a mask inside degree strata (ADR-0021 § 1).

    ``M_perm = M[perm]`` with ``perm`` from :func:`stratified_row_permutation`.
    A row permutation keeps every node size and every pairwise overlap
    (``M_permᵀ M_perm = MᵀM``); only the identity of the proteins changes.

    Args:
        M: Deduplicated mask of shape ``(n_proteins, K)``.
        strata: Output of :func:`degree_strata` on the mask's degrees.
        rng: NumPy generator, ``np.random.default_rng(seed)``.

    Returns:
        Permuted boolean mask with the same shape.
    """
    Mb = to_bool_mask(M)
    perm = stratified_row_permutation(Mb.shape[0], strata, rng)
    return np.ascontiguousarray(Mb[perm])


# -----------------------------------------------------------------------------
# Curveball (ADR-0021 § 3).
# -----------------------------------------------------------------------------


def _kept_fraction_sets(
    current: list[set[int]], reference: list[frozenset[int]], total: int
) -> float:
    """Fraction of reference connections still present, from node sets."""
    if total == 0:
        return float("nan")
    kept = sum(len(cur & ref) for cur, ref in zip(current, reference, strict=True))
    return kept / total


def curveball_randomize(
    M: Any,
    rng: np.random.Generator,
    n_steps: int,
    log_every: int = 1000,
) -> tuple[BoolMatrix, CurveballLog]:
    """Randomize a mask with the Curveball algorithm (Strona et al. 2014).

    Each step draws two distinct nodes uniformly. The proteins that belong to
    one node but not the other are pooled, shuffled and redistributed, each
    node getting back as many as it had; shared proteins stay. Node sizes and
    protein degrees are preserved exactly. A step in which no protein can
    move (one private set is empty) still counts as a step, the condition
    under which Carstens (2015) proved uniform sampling.

    Args:
        M: Mask of shape ``(n_proteins, K)`` with ``K >= 2``.
        rng: NumPy generator, ``np.random.default_rng(seed)``.
        n_steps: Number of steps (trades), failed ones included.
        log_every: Record the fraction of input connections kept every this
            many steps; ``0`` disables the trace.

    Returns:
        ``(randomized mask, log)``.

    Raises:
        ValueError: If ``K < 2``, ``n_steps < 0`` or ``log_every < 0``.
    """
    Mb = to_bool_mask(M)
    n_rows, K = Mb.shape
    if K < 2:
        raise ValueError(f"Curveball needs at least 2 nodes; got K={K}.")
    if n_steps < 0 or log_every < 0:
        raise ValueError("n_steps and log_every must be non-negative.")

    reference = [frozenset(np.flatnonzero(Mb[:, j]).tolist()) for j in range(K)]
    nodes = [set(ref) for ref in reference]
    total = int(Mb.sum())

    # Draw every node pair up front: a uniform ordered pair of distinct nodes.
    first = rng.integers(0, K, size=n_steps)
    second = rng.integers(0, K - 1, size=n_steps)
    second = second + (second >= first)

    n_failed = 0
    n_empty_pool = 0
    trace: list[tuple[int, float]] = []
    for step in range(n_steps):
        a, b = int(first[step]), int(second[step])
        A, B = nodes[a], nodes[b]
        a_only = A - B
        b_only = B - A
        if not a_only or not b_only:
            n_failed += 1
            if not a_only and not b_only:
                n_empty_pool += 1
        else:
            pool = np.fromiter(sorted(a_only | b_only), dtype=np.int64)
            rng.shuffle(pool)
            n_a = len(a_only)
            shared = A & B
            nodes[a] = shared | set(pool[:n_a].tolist())
            nodes[b] = shared | set(pool[n_a:].tolist())
        if log_every and (step + 1) % log_every == 0:
            trace.append((step + 1, _kept_fraction_sets(nodes, reference, total)))

    out = np.zeros((n_rows, K), dtype=bool)
    for j, members in enumerate(nodes):
        if members:
            out[np.fromiter(members, dtype=np.int64), j] = True
    log = CurveballLog(
        n_steps=n_steps, n_failed=n_failed, n_empty_pool=n_empty_pool, trace=trace
    )
    return out, log


# -----------------------------------------------------------------------------
# Co-expression modules (ADR-0021 § 4).
# -----------------------------------------------------------------------------


def _finite_matrix(X: npt.ArrayLike, name: str) -> npt.NDArray[Any]:
    """``X`` as a 2-D finite array with at least two rows."""
    values = np.asarray(X)
    if values.ndim != 2:
        raise ValueError(f"{name} must be 2-D; got shape {values.shape}.")
    if values.shape[0] < 2:
        raise ValueError(f"{name} needs at least 2 rows; got {values.shape[0]}.")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"{name} must be numeric; got dtype {values.dtype}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return values


def centered_ranks(X: npt.ArrayLike) -> FloatArray:
    """Average ranks of every column, minus their mean ``(n + 1) / 2``.

    Ties (e.g. the train-median imputed cells, ADR-0016) get the mean of the
    ranks they span, as in Spearman's coefficient with ties. Every entry is a
    multiple of 1/2, so sums of products of these values are exact in
    float64 for any summation order while ``n³ / 4 < 2⁵¹``: the
    rank cross-products of :func:`spearman_correlation` are then identical on
    every machine and BLAS (checked in ``tests/test_coexpression.py``).

    Args:
        X: Matrix ``(n_rows, n_columns)`` without NaN.

    Returns:
        float64 array with the shape of ``X``.

    Raises:
        ValueError: If ``X`` is not a finite 2-D numeric matrix with at least
            two rows.
    """
    values = _finite_matrix(X, "X")
    ranks = np.asarray(rankdata(values, method="average", axis=0), dtype=np.float64)
    ranks -= (values.shape[0] + 1) / 2.0
    return ranks


def spearman_correlation(X: npt.ArrayLike) -> FloatArray:
    """Spearman correlation between the columns of a matrix.

    Pearson correlation of the average ranks of each column
    (:func:`centered_ranks`), the coefficient of :func:`scipy.stats.spearmanr`
    with ties. The cross-products are exact (see :func:`centered_ranks`) and
    the normalization divides each entry by the product of the two rank
    norms, so the result is exactly symmetric and does not depend on the BLAS
    library. A column that is constant on these rows has no defined
    correlation: its row and column are set to 0 (diagonal 1).

    Args:
        X: Matrix ``(n_rows, n_columns)`` without NaN, e.g. the z-scored
            train fold restricted to the assigned proteins (a rank statistic:
            the z-score does not change it).

    Returns:
        float64 array ``(n_columns, n_columns)`` with values in ``[-1, 1]``
        and a unit diagonal.

    Raises:
        ValueError: If ``X`` is not a finite 2-D numeric matrix with at least
            two rows.
    """
    ranks = centered_ranks(X)
    cross = np.asarray(ranks.T @ ranks, dtype=np.float64)
    norms_sq = np.diagonal(cross).copy()
    constant = norms_sq <= 0.0
    norms = np.sqrt(np.where(constant, 1.0, norms_sq))
    cross /= np.outer(norms, norms)
    np.clip(cross, -1.0, 1.0, out=cross)
    if constant.any():
        cross[constant, :] = 0.0
        cross[:, constant] = 0.0
    np.fill_diagonal(cross, 1.0)
    return cross


def _module_sizes(sizes: npt.ArrayLike, n_proteins: int) -> IntArray:
    """Validated module sizes, 1-D integers in ``[1, n_proteins]``."""
    raw = np.asarray(sizes)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"sizes must be a non-empty 1-D array; got {raw.shape}.")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.all(np.equal(np.mod(raw, 1), 0)):
            raise ValueError("sizes must be integers.")
    out: IntArray = raw.astype(np.int64)
    if out.min() < 1 or out.max() > n_proteins:
        raise ValueError(
            f"Module sizes must lie in [1, {n_proteins}]; got "
            f"[{int(out.min())}, {int(out.max())}]."
        )
    return out


def coexpression_modules(
    abs_corr: npt.ArrayLike,
    sizes: npt.ArrayLike,
    rng: np.random.Generator,
    *,
    candidates: npt.ArrayLike | None = None,
) -> CoexpModules:
    """Seed-and-neighbours co-expression modules (ADR-0021 § 4).

    The seeds are a uniformly random ordered sample, without replacement, of
    the candidate proteins: ``candidates[rng.permutation(n_candidates)[:K]]``,
    so module ``j`` gets the ``j``-th draw and no two modules share a seed.
    Module ``j`` is its seed ``g_j`` plus the ``sizes[j] − 1`` other proteins
    with the largest ``|ρ|`` to ``g_j``; ties in ``|ρ|`` go to the lower row
    index (a stable sort), so the result is a function of the matrix and the
    generator only. Memberships per protein are not constrained: a protein
    can be in several modules or in none (ADR-0021 § 4.3–4.4).

    Args:
        abs_corr: Square matrix ``(n_proteins, n_proteins)`` of ``|ρ|``,
            e.g. ``np.abs(spearman_correlation(X_train_assigned))``.
        sizes: Size of every module, in node order (the expert node sizes).
        rng: Generator of this fold and version
            (:func:`tfm.data.coexpression.coexp_rng`).
        candidates: Row indices that may be drawn as seeds (default: every
            row). The fold-level builder passes the proteins that are not
            constant on the train fold.

    Returns:
        A :class:`CoexpModules`.

    Raises:
        ValueError: If ``abs_corr`` is not square and finite, a size is out of
            range, or there are fewer candidates than modules.
    """
    A = np.asarray(abs_corr, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"abs_corr must be square; got shape {A.shape}.")
    if not np.isfinite(A).all():
        raise ValueError("abs_corr contains NaN or infinite values.")
    n_proteins = int(A.shape[0])
    module_sizes = _module_sizes(sizes, n_proteins)
    if candidates is None:
        pool: IntArray = np.arange(n_proteins, dtype=np.int64)
    else:
        pool = np.unique(np.asarray(candidates, dtype=np.int64))
        if pool.size and (pool.min() < 0 or pool.max() >= n_proteins):
            raise ValueError("candidates hold row indices out of range.")
    n_modules = int(module_sizes.size)
    if pool.size < n_modules:
        raise ValueError(
            f"{n_modules} modules need as many distinct seeds; only {pool.size} "
            "candidate proteins."
        )
    seeds: IntArray = pool[rng.permutation(pool.size)[:n_modules]].astype(np.int64)
    mask = np.zeros((n_proteins, n_modules), dtype=bool)
    for j in range(n_modules):
        g = int(seeds[j])
        mask[g, j] = True
        n_neighbours = int(module_sizes[j]) - 1
        if n_neighbours:
            row = A[g].copy()
            row[g] = -np.inf
            order = np.argsort(-row, kind="stable")
            mask[order[:n_neighbours], j] = True
    return CoexpModules(mask=mask, seeds=seeds)


def non_constant_columns(X: npt.ArrayLike) -> IntArray:
    """Indices of the columns that take more than one value on these rows."""
    values = _finite_matrix(X, "X")
    varying: IntArray = np.flatnonzero(np.any(values != values[:1], axis=0)).astype(
        np.int64
    )
    return varying


def coexpression_mask(
    X_train_assigned: npt.ArrayLike,
    expert_sizes: npt.ArrayLike,
    rng: np.random.Generator,
) -> BoolMatrix:
    """Co-expression mask of one fold and version (ADR-0021 § 4).

    Spearman correlation among the assigned proteins on the train rows
    (:func:`spearman_correlation`), then one module per expert node with the
    node's size (:func:`coexpression_modules`); proteins that are constant on
    the train fold are never drawn as seeds. Only the train matrix enters:
    held-out rows cannot change the result.

    Args:
        X_train_assigned: Train-fold matrix ``(n_train, n_assigned)`` of the
            assigned proteins (the z-scored float32 fold matrix restricted to
            the rows of the expert mask with at least one node).
        expert_sizes: ``(K,)`` expert node sizes, in expert column order.
        rng: Generator of this fold and version.

    Returns:
        Boolean ``(n_assigned, K)`` mask whose column sums equal
        ``expert_sizes``.
    """
    values = _finite_matrix(X_train_assigned, "X_train_assigned")
    abs_corr = np.abs(spearman_correlation(values))
    return coexpression_modules(
        abs_corr, expert_sizes, rng, candidates=non_constant_columns(values)
    ).mask


def hierarchical_modules(abs_corr: npt.ArrayLike, n_clusters: int) -> BoolMatrix:
    """Average-linkage clusters on ``1 − |ρ|`` cut at ``n_clusters`` groups.

    The exploratory data-derived variant of ADR-0021 (alternatives): a
    partition of the proteins, so every protein is in exactly one module and
    the module sizes are whatever the tree gives. The tree is
    :func:`scipy.cluster.hierarchy.linkage` with ``method="average"`` on the
    condensed distances, cut with ``fcluster(criterion="maxclust")``, which
    can return fewer groups than asked when merge heights tie. Columns are
    ordered by the lowest row index of each cluster, so the layout does not
    depend on scipy's label numbering.

    Args:
        abs_corr: Square ``|ρ|`` matrix with a unit diagonal.
        n_clusters: Number of groups (``K``).

    Returns:
        Boolean ``(n_proteins, n_found)`` mask with one ``True`` per row.

    Raises:
        ValueError: If ``abs_corr`` is not square, symmetric and finite, or
            ``n_clusters`` is not in ``[1, n_proteins]``.
    """
    A = np.asarray(abs_corr, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"abs_corr must be square; got shape {A.shape}.")
    if not np.isfinite(A).all():
        raise ValueError("abs_corr contains NaN or infinite values.")
    if not np.array_equal(A, A.T):
        raise ValueError("abs_corr must be exactly symmetric.")
    n_proteins = int(A.shape[0])
    if not 1 <= n_clusters <= n_proteins:
        raise ValueError(f"n_clusters must lie in [1, {n_proteins}]; got {n_clusters}.")
    distance = np.clip(1.0 - A, 0.0, None)
    np.fill_diagonal(distance, 0.0)
    if n_proteins == 1:
        return np.ones((1, 1), dtype=bool)
    tree = linkage(squareform(distance, checks=False), method="average")
    labels = np.asarray(fcluster(tree, t=n_clusters, criterion="maxclust"))
    _, first_row = np.unique(labels, return_index=True)
    ordered_labels = labels[np.sort(first_row)]
    mask = labels[:, None] == ordered_labels[None, :]
    return np.ascontiguousarray(mask)


def embed_rows(M_rows: npt.ArrayLike, rows: npt.ArrayLike, n_rows: int) -> BoolMatrix:
    """Place a mask over a subset of rows into a full-height mask.

    Args:
        M_rows: Boolean ``(len(rows), K)`` mask over the given rows.
        rows: Row index of each row of ``M_rows`` in the full mask (e.g. the
            assigned proteins in ``somascan_log2`` column order).
        n_rows: Height of the full mask (7,005).

    Returns:
        Boolean ``(n_rows, K)`` with zero rows outside ``rows``.

    Raises:
        ValueError: On a length mismatch, a repeated or out-of-range row.
    """
    sub = to_bool_mask(M_rows)
    idx = np.asarray(rows, dtype=np.int64)
    if idx.ndim != 1 or idx.size != sub.shape[0]:
        raise ValueError(
            f"rows has {idx.size} entries for a mask with {sub.shape[0]} rows."
        )
    if idx.size and (idx.min() < 0 or idx.max() >= n_rows):
        raise ValueError("rows hold indices out of range.")
    if np.unique(idx).size != idx.size:
        raise ValueError("rows must not repeat.")
    full = np.zeros((n_rows, sub.shape[1]), dtype=bool)
    full[idx] = sub
    return full


def best_match_jaccard(M: Any, reference: Any) -> FloatArray:
    """For every node of ``M``, its largest Jaccard index with a reference node.

    Args:
        M: Mask ``(n_proteins, K)``, e.g. a co-expression mask.
        reference: Mask ``(n_proteins, K_ref)`` on the same rows, e.g. the
            expert mask.

    Returns:
        ``(K,)`` values in ``[0, 1]`` (0 for an empty node).

    Raises:
        ValueError: If the masks have different heights.
    """
    a = sparse.csc_matrix(to_bool_mask(M)).astype(np.int64)
    b = sparse.csc_matrix(to_bool_mask(reference)).astype(np.int64)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Row mismatch: {a.shape[0]} vs {b.shape[0]}.")
    inter = np.asarray((a.T @ b).toarray(), dtype=np.float64)
    size_a = np.asarray(a.sum(axis=0), dtype=np.float64).ravel()
    size_b = np.asarray(b.sum(axis=0), dtype=np.float64).ravel()
    union = size_a[:, None] + size_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    best: FloatArray = (
        jac.max(axis=1) if jac.shape[1] else np.zeros(jac.shape[0], dtype=np.float64)
    )
    return best


def module_summary(
    M: Any, n_assigned: int, jaccard_threshold: float = 0.2
) -> dict[str, float]:
    """Coverage and overlap of a set of modules (for the construction log).

    Args:
        M: Mask ``(n_proteins, K)``; full height or assigned rows only.
        n_assigned: Number of assigned proteins, the denominator of the
            coverage (5,305 for the expert mask).
        jaccard_threshold: Threshold for counting node pairs with a high
            Jaccard index (strict inequality), as in :func:`mask_summary`.

    Returns:
        ``K``, ``nnz``, ``n_covered`` (proteins in at least one module),
        ``coverage`` (``n_covered / n_assigned``), ``mean_jaccard`` and
        ``max_jaccard`` over the ``K(K − 1)/2`` node pairs,
        ``n_pairs_jaccard_gt``, ``n_duplicate_modules`` (modules identical to
        an earlier one), ``singletons`` (modules of one protein), size
        quantiles (``size_*``) and membership quantiles over the covered
        proteins (``memberships_*``).

    Raises:
        ValueError: If ``n_assigned`` is not positive.
    """
    if n_assigned < 1:
        raise ValueError(f"n_assigned must be positive; got {n_assigned}.")
    Mb = to_bool_mask(M)
    n_modules = int(Mb.shape[1])
    sizes = Mb.sum(axis=0)
    degrees = Mb.sum(axis=1)
    covered = degrees[degrees > 0]
    jac = jaccard_matrix(Mb)
    upper = jac[np.triu_indices(n_modules, k=1)]
    columns = sparse.csc_matrix(Mb)
    seen: set[bytes] = set()
    n_duplicates = 0
    for j in range(n_modules):
        key = np.asarray(
            columns.indices[columns.indptr[j] : columns.indptr[j + 1]], dtype=np.int64
        )
        digest = np.sort(key).tobytes()
        if digest in seen:
            n_duplicates += 1
        seen.add(digest)
    out: dict[str, float] = {
        "K": float(n_modules),
        "nnz": float(Mb.sum()),
        "n_covered": float(covered.size),
        "coverage": float(covered.size / n_assigned),
        "mean_jaccard": float(upper.mean()) if upper.size else float("nan"),
        "max_jaccard": float(upper.max()) if upper.size else float("nan"),
        "n_pairs_jaccard_gt": float(np.count_nonzero(upper > jaccard_threshold)),
        "n_duplicate_modules": float(n_duplicates),
        "singletons": float(np.count_nonzero(sizes == 1)),
    }
    out.update(_quantiles(sizes, "size"))
    out.update(_quantiles(covered, "memberships"))
    return out


# -----------------------------------------------------------------------------
# Summaries and comparisons.
# -----------------------------------------------------------------------------


def mask_summary(M: Any, jaccard_threshold: float = 0.2) -> dict[str, float]:
    """Headline numbers of a mask.

    Args:
        M: Mask of shape ``(n_proteins, K)``.
        jaccard_threshold: Threshold for counting node pairs with a high
            Jaccard index (strict inequality).

    Returns:
        ``K``, ``nnz``, ``covered_proteins`` (degree ≥ 1), ``mean_degree``
        over covered proteins, node-size quantiles (``size_*``), degree
        quantiles over covered proteins (``degree_*``) and
        ``n_pairs_jaccard_gt`` (pairs ``a < b`` above the threshold).
    """
    Mb = to_bool_mask(M)
    sizes = Mb.sum(axis=0)
    degrees = Mb.sum(axis=1)
    covered = degrees[degrees > 0]
    out: dict[str, float] = {
        "K": float(Mb.shape[1]),
        "nnz": float(Mb.sum()),
        "covered_proteins": float(covered.size),
        "mean_degree": float(covered.mean()) if covered.size else 0.0,
    }
    out.update(_quantiles(sizes, "size"))
    out.update(_quantiles(covered, "degree"))
    out["n_pairs_jaccard_gt"] = float(len(jaccard_pairs(Mb, jaccard_threshold)))
    return out


def compare_to_reference(
    reference: Any,
    other: Any,
    reference_pairs: IntArray | None = None,
    reference_gram: IntArray | None = None,
) -> dict[str, float]:
    """How much of a reference mask a control mask keeps.

    Args:
        reference: Expert mask of shape ``(n_proteins, K)``.
        other: Control mask with the same shape and node order.
        reference_pairs: Optional ``(n_pairs, 2)`` node pairs (e.g. the
            reference pairs with Jaccard > 0.2) whose Jaccard in ``other`` is
            returned as ``pairs_max_jaccard``.
        reference_gram: Optional precomputed ``gram_matrix(reference)``, to
            avoid recomputing it when many controls share one reference.

    Returns:
        ``frac_kept`` (shared connections over reference connections),
        ``mean_abs_degree_change`` over the reference's covered proteins,
        ``gram_equal`` (1.0 when ``otherᵀother == referenceᵀreference``) and,
        when ``reference_pairs`` is given, ``pairs_max_jaccard``.

    Raises:
        ValueError: If the shapes differ.
    """
    ref = to_bool_mask(reference)
    ctl = to_bool_mask(other)
    if ref.shape != ctl.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {ctl.shape}.")
    deg_ref = ref.sum(axis=1)
    deg_ctl = ctl.sum(axis=1)
    covered = deg_ref > 0
    gram_ref = gram_matrix(ref) if reference_gram is None else reference_gram
    out: dict[str, float] = {
        "frac_kept": (
            float((ref & ctl).sum() / ref.sum()) if ref.any() else float("nan")
        ),
        "mean_abs_degree_change": (
            float(np.abs(deg_ctl - deg_ref)[covered].mean()) if covered.any() else 0.0
        ),
        "gram_equal": float(np.array_equal(gram_matrix(ctl), gram_ref)),
    }
    if reference_pairs is not None:
        if len(reference_pairs):
            jac = jaccard_matrix(ctl)
            values = jac[reference_pairs[:, 0], reference_pairs[:, 1]]
            out["pairs_max_jaccard"] = float(values.max())
        else:
            out["pairs_max_jaccard"] = float("nan")
    return out


# -----------------------------------------------------------------------------
# Persistence.
# -----------------------------------------------------------------------------


def save_mask_npz(path: str | Path, M: Any) -> str:
    """Save a mask as a boolean CSR ``.npz`` with byte-stable content.

    The file has the layout of :func:`scipy.sparse.save_npz` (it loads with
    :func:`scipy.sparse.load_npz` as a ``csr_matrix``), but every ZIP entry
    carries a fixed timestamp, so the same mask always gives the same bytes
    and sha256.

    Args:
        path: Destination ``.npz`` path; parent directories are created.
        M: Mask of shape ``(n_proteins, K)``.

    Returns:
        sha256 hex digest of the written file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csr = sparse.csr_matrix(to_bool_mask(M))
    csr.sort_indices()
    arrays: dict[str, npt.NDArray[Any]] = {
        "indices": np.asarray(csr.indices),
        "indptr": np.asarray(csr.indptr),
        "format": np.asarray(b"csr"),
        "shape": np.asarray(csr.shape),
        "data": np.asarray(csr.data, dtype=np.bool_),
    }
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key, value in arrays.items():
            info = zipfile.ZipInfo(f"{key}.npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            with zf.open(info, mode="w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, value, allow_pickle=False)
    return sha256_file(out_path)


def sha256_file(path: str | Path) -> str:
    """sha256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
