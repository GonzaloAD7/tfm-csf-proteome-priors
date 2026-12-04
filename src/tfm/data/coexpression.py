"""Co-expression masks per fold: seeding, construction and cache.

The data-derived control of ADR-0021 § 4: for each expert node of size c_j, a
seed protein drawn at random among the assigned proteins and its c_j − 1 most
correlated assigned proteins by |Spearman ρ|, computed on the train rows of
the fold only. The pure computations are in :mod:`tfm.data.masks`
(:func:`~tfm.data.masks.spearman_correlation`,
:func:`~tfm.data.masks.coexpression_modules`,
:func:`~tfm.data.masks.hierarchical_modules`); this module fixes how they are
applied to a fold:

* **Input:** the fold's z-scored float32 train matrix
  (:func:`tfm.data.fold_pipeline.fold_matrices`), outer train or inner train,
  all 7,005 columns in ``somascan_log2`` order. Nothing else: no held-out row,
  no outcome.
* **Layout:** the expert mask fixes the assigned proteins (rows with at least
  one node), the dense block (its empty rows, which must equal
  ``unassigned_rows.npy``) and the node sizes (:class:`ExpertLayout`). Every
  co-expression mask is a full-height ``(7,005, K)`` boolean matrix with zero
  rows for the dense block and for the assigned proteins that fall in no
  module: the Pathway-AE takes it with the same ``unassigned`` array as the
  expert mask, so the dense block is the same 1,700 proteins, and the
  uncovered proteins leave the variant (:mod:`tfm.models.pathway_ae`).
* **Seeds:** version ``v`` of fold ``(rep, outer, inner)`` draws from
  ``SeedSequence([base_seed, 505, rep, outer, level, v])`` with ``level`` 0 on
  the outer fold and ``inner + 1`` on an inner fold (the convention of the
  early-stopping split of :mod:`tfm.training.representations`, stream 504).
  The generator never depends on the mask kind, the model seed or the order
  in which folds are built.
* **Variants:** ``primary`` (``coexp_vNN``, 10 versions, the H2 arm);
  ``resid`` (``coexp_resid_vNN``, exploratory): the same seeds, with the
  correlations computed after removing the train PC1, the dominant axis;
  ``hclust`` (``coexp_hclust``, exploratory, one per fold): average-linkage
  clustering on 1 − |ρ| cut at K groups, a partition without overlaps.
* **Cache:** ``data/interim/coexp/rep{r}_outer{k}[_inner{j}]_v{vv}.npz`` (the
  ``.npz`` layout of :func:`~tfm.data.masks.save_mask_npz`, byte-stable) and
  ``manifest.csv`` with the sha256 of every file and the key of the inputs
  that built it (:func:`coexp_key`: the sha256 of the train matrix, of the
  expert layout, the fold, version, variant, seed and :data:`COEXP_VERSION`).
  :func:`fold_coexpression_mask` returns a cached mask only if its key and
  its sha256 match, and otherwise builds it in memory or raises; only
  ``scripts/05d_coexpression_masks.py`` writes the cache.

Logs and errors carry counts and hashes, never RIDs.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy
from scipy import sparse

from tfm.data.masks import (
    BoolMatrix,
    IntArray,
    coexpression_modules,
    embed_rows,
    hierarchical_modules,
    non_constant_columns,
    save_mask_npz,
    sha256_file,
    spearman_correlation,
    to_bool_mask,
)
from tfm.data.preprocessing import apply_remove_pc1, fit_remove_pc1
from tfm.utils.logging import get_logger

logger = get_logger(__name__)

#: Bump whenever the construction changes: every cached key then misses.
COEXP_VERSION: Final[int] = 1
#: Tag of the co-expression stream in the seed sequence (the early-stopping
#: split of :mod:`tfm.training.representations` is 504).
COEXP_STREAM: Final[int] = 505
#: Versions of the primary variant per fold (ADR-0021 § 4.5).
N_VERSIONS: Final[int] = 10
#: Version used to tune the co-expression arm (ADR-0021 § 4.5).
TUNING_VERSION: Final[int] = 1
#: Name of the manifest inside the cache directory.
MANIFEST_NAME: Final[str] = "manifest.csv"

Variant = Literal["primary", "resid", "hclust"]
#: Variants in build order: the H2 arm first, then the exploratory ones.
VARIANTS: Final[tuple[str, ...]] = ("primary", "resid", "hclust")
#: Variants whose module sizes equal the expert node sizes.
SIZED_VARIANTS: Final[tuple[str, ...]] = ("primary", "resid")
_MASK_ID_PREFIX: Final[dict[str, str]] = {
    "primary": "coexp_v",
    "resid": "coexp_resid_v",
}
_HCLUST_MASK_ID: Final[str] = "coexp_hclust"
#: dtype of the fold matrices (:mod:`tfm.data.fold_pipeline`, ``OUTPUT_DTYPE``).
_TRAIN_DTYPE = np.dtype(np.float32)

MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "file",
    "mask_id",
    "variant",
    "version",
    "rep",
    "outer",
    "inner",
    "level",
    "key",
    "sha256",
    "train_sha256",
    "layout_sha256",
    "coexp_version",
    "base_seed",
    "n_rows",
    "K",
    "nnz",
    "n_covered",
    "numpy_version",
    "scipy_version",
)


# -----------------------------------------------------------------------------
# Names, seeds and keys.
# -----------------------------------------------------------------------------


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}; got {variant!r}.")


def _check_version(variant: str, version: int | None) -> int:
    """Validated version number (0 stands for the single ``hclust`` mask)."""
    _check_variant(variant)
    if variant == "hclust":
        if version not in (None, 0):
            raise ValueError("The hclust variant has a single mask: version None.")
        return 0
    if version is None or isinstance(version, bool) or int(version) != version:
        raise ValueError(f"version must be an integer ≥ 1; got {version!r}.")
    if not 1 <= int(version) <= 99:
        raise ValueError(f"version must lie in [1, 99]; got {version}.")
    return int(version)


def _check_fold(rep: int, outer: int, inner: int | None) -> tuple[int, int, int]:
    """Validated fold identity and its level code (0 outer, ``inner + 1``)."""
    for name, value in (("rep", rep), ("outer", outer)):
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"{name} must be an integer; got {value!r}.")
    if rep < 1:
        raise ValueError(f"rep is 1-based; got {rep}.")
    if outer < 0:
        raise ValueError(f"outer must be ≥ 0; got {outer}.")
    if inner is not None and (isinstance(inner, bool) or inner < 0):
        raise ValueError(f"inner must be None or ≥ 0; got {inner!r}.")
    level = 0 if inner is None else int(inner) + 1
    return int(rep), int(outer), level


def coexp_mask_id(version: int | None, variant: str = "primary") -> str:
    """``coexp_v01`` … ``coexp_v10``, ``coexp_resid_vNN`` or ``coexp_hclust``."""
    number = _check_version(variant, version)
    if variant == "hclust":
        return _HCLUST_MASK_ID
    return f"{_MASK_ID_PREFIX[variant]}{number:02d}"


def parse_coexp_mask_id(mask_id: str) -> tuple[str, int | None]:
    """Inverse of :func:`coexp_mask_id`: ``(variant, version)``.

    Raises:
        ValueError: If ``mask_id`` is not a co-expression mask id.
    """
    if mask_id == _HCLUST_MASK_ID:
        return "hclust", None
    # Longest prefix first: "coexp_resid_v" also starts with "coexp_".
    for variant in ("resid", "primary"):
        prefix = _MASK_ID_PREFIX[variant]
        tail = mask_id[len(prefix) :]
        if mask_id.startswith(prefix) and len(tail) == 2 and tail.isdigit():
            version = int(tail)
            _check_version(variant, version)
            return variant, version
    raise ValueError(f"Not a co-expression mask id: {mask_id!r}.")


def coexp_file_name(
    rep: int,
    outer: int,
    inner: int | None,
    version: int | None,
    variant: str = "primary",
) -> str:
    """``rep{r}_outer{k}[_inner{j}]_v{vv}.npz`` (``_resid_v{vv}``, ``_hclust``)."""
    _check_fold(rep, outer, inner)
    number = _check_version(variant, version)
    stem = f"rep{int(rep)}_outer{int(outer)}"
    if inner is not None:
        stem += f"_inner{int(inner)}"
    if variant == "primary":
        return f"{stem}_v{number:02d}.npz"
    if variant == "resid":
        return f"{stem}_resid_v{number:02d}.npz"
    return f"{stem}_hclust.npz"


def coexp_rng(
    base_seed: int, rep: int, outer: int, inner: int | None, version: int
) -> np.random.Generator:
    """Generator of one fold and version.

    ``default_rng(SeedSequence([base_seed, 505, rep, outer, level, version]))``
    with ``level`` 0 on the outer fold and ``inner + 1`` on an inner fold. The
    ``resid`` variant uses the generator of the same version, so it draws the
    same seed proteins as the primary variant.

    Raises:
        ValueError: On a negative seed or an invalid fold or version.
    """
    if isinstance(base_seed, bool) or int(base_seed) != base_seed or base_seed < 0:
        raise ValueError(
            f"base_seed must be a non-negative integer; got {base_seed!r}."
        )
    rep_, outer_, level = _check_fold(rep, outer, inner)
    number = _check_version("primary", version)
    sequence = np.random.SeedSequence(
        [int(base_seed), COEXP_STREAM, rep_, outer_, level, number]
    )
    return np.random.default_rng(sequence)


def _train_values(X_train: pd.DataFrame, n_rows: int) -> npt.NDArray[np.float32]:
    """The train matrix as a float32 array, after the contract checks."""
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "X_train must be the fold's DataFrame (fold_matrices); got "
            f"{type(X_train).__name__}."
        )
    if X_train.shape[1] != n_rows:
        raise ValueError(
            f"X_train has {X_train.shape[1]} columns; the mask has {n_rows} rows."
        )
    if X_train.shape[0] < 3:
        raise ValueError(f"X_train needs at least 3 rows; got {X_train.shape[0]}.")
    if any(np.dtype(dt) != _TRAIN_DTYPE for dt in X_train.dtypes):
        raise ValueError("X_train must be float32, as returned by the fold pipeline.")
    values = np.ascontiguousarray(X_train.to_numpy(dtype=_TRAIN_DTYPE))
    if not np.isfinite(values).all():
        raise ValueError("X_train contains NaN or infinite values.")
    return values


def train_matrix_sha256(X_train: pd.DataFrame) -> str:
    """sha256 of a fold's train matrix: columns, row index, shape and values.

    Two calls agree only on the same float32 matrix with the same labels, so a
    cached mask is used only with the exact matrix that built it.

    Raises:
        TypeError: If ``X_train`` is not a DataFrame.
        ValueError: If it is not float32.
    """
    values = _train_values(X_train, int(X_train.shape[1]))
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "columns": [str(c) for c in X_train.columns],
                "index": [str(i) for i in X_train.index],
                "shape": list(values.shape),
                "dtype": _TRAIN_DTYPE.name,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def coexp_key(
    *,
    train_sha256: str,
    layout_sha256: str,
    rep: int,
    outer: int,
    inner: int | None,
    version: int | None,
    variant: str,
    base_seed: int,
) -> str:
    """Key of one cached mask: everything its content depends on.

    The library versions are recorded in the manifest but are not part of the
    key: the cached files are the artifact (like the split files), so another
    machine uses the copied masks instead of rebuilding them.
    """
    _check_fold(rep, outer, inner)
    number = _check_version(variant, version)
    payload = json.dumps(
        {
            "coexp_version": COEXP_VERSION,
            "variant": variant,
            "version": number,
            "rep": int(rep),
            "outer": int(outer),
            "inner": None if inner is None else int(inner),
            "base_seed": int(base_seed),
            "train_sha256": train_sha256,
            "layout_sha256": layout_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


# -----------------------------------------------------------------------------
# Expert layout.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpertLayout:
    """What the expert mask fixes for every co-expression mask.

    Attributes:
        n_rows: Mask height (proteome columns, 7,005).
        assigned: Rows with at least one expert node (5,305), ascending.
        unassigned: The dense block (1,700), ascending: the expert mask's
            empty rows, equal to ``unassigned_rows.npy``.
        sizes: ``(K,)`` expert node sizes, in expert column order.
        sha256: Identity of ``(n_rows, assigned, unassigned, sizes)``.
        source_sha256: sha256 of the expert mask file, when read from disk.
    """

    n_rows: int
    assigned: IntArray
    unassigned: IntArray
    sizes: IntArray
    sha256: str
    source_sha256: str | None = None

    @property
    def n_assigned(self) -> int:
        """Number of assigned proteins."""
        return int(self.assigned.size)

    @property
    def K(self) -> int:  # noqa: N802 — the ADRs' name for the node count.
        """Number of nodes."""
        return int(self.sizes.size)

    @classmethod
    def from_mask(
        cls,
        mask: Any,
        unassigned_rows: npt.ArrayLike,
        *,
        source_sha256: str | None = None,
    ) -> ExpertLayout:
        """Build the layout from the expert mask and the dense-block rows.

        Raises:
            ValueError: If ``unassigned_rows`` differs from the mask's empty
                rows, or the mask has an empty node.
        """
        Mb = to_bool_mask(mask)
        degrees = Mb.sum(axis=1)
        empty = np.flatnonzero(degrees == 0).astype(np.int64)
        unassigned = np.sort(np.asarray(unassigned_rows, dtype=np.int64).ravel())
        if not np.array_equal(empty, unassigned):
            raise ValueError(
                f"The expert mask has {empty.size} empty rows but unassigned_rows "
                f"lists {unassigned.size}; they must be the same dense block."
            )
        sizes = Mb.sum(axis=0).astype(np.int64)
        if sizes.size == 0 or int(sizes.min()) < 1:
            raise ValueError("The expert mask has no node or an empty node.")
        assigned = np.flatnonzero(degrees > 0).astype(np.int64)
        digest = hashlib.sha256()
        digest.update(json.dumps({"n_rows": int(Mb.shape[0])}).encode("ascii"))
        for array in (assigned, unassigned, sizes):
            digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
        return cls(
            n_rows=int(Mb.shape[0]),
            assigned=assigned,
            unassigned=unassigned,
            sizes=sizes,
            sha256=digest.hexdigest(),
            source_sha256=source_sha256,
        )


def read_expert_layout(
    masks_dir: str | Path, name: str = "expert_tau1"
) -> ExpertLayout:
    """Read the expert mask and ``unassigned_rows.npy``, sha256-checked.

    Args:
        masks_dir: ``data/processed/masks``.
        name: Expert mask name.

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If the mask's sha256 differs from ``manifest.csv`` or the
            layout is inconsistent (:meth:`ExpertLayout.from_mask`).
    """
    root = Path(masks_dir)
    manifest_path = root / "manifest.csv"
    mask_path = root / f"{name}.npz"
    unassigned_path = root / "unassigned_rows.npy"
    for path in (manifest_path, mask_path, unassigned_path):
        if not path.exists():
            raise FileNotFoundError(f"Mask input not found: {path}.")
    manifest = pd.read_csv(manifest_path).set_index("file")
    if mask_path.name not in manifest.index:
        raise ValueError(f"{mask_path.name} is not in {manifest_path}.")
    digest = sha256_file(mask_path)
    if digest != str(manifest.loc[mask_path.name, "sha256"]):
        raise ValueError(f"{mask_path.name}: sha256 differs from the mask manifest.")
    return ExpertLayout.from_mask(
        sparse.load_npz(mask_path),
        np.load(unassigned_path),
        source_sha256=digest,
    )


# -----------------------------------------------------------------------------
# Construction.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class CoexpMask:
    """One co-expression mask of one fold.

    Attributes:
        mask_id: :func:`coexp_mask_id`.
        variant: ``primary``, ``resid`` or ``hclust``.
        version: Version (``None`` for ``hclust``).
        mask: Full-height boolean ``(n_rows, K)`` mask.
        seeds: Seed protein of each module as a row of the full mask
            (``None`` for ``hclust``).
        key: :func:`coexp_key`.
    """

    mask_id: str
    variant: str
    version: int | None
    mask: BoolMatrix
    seeds: IntArray | None
    key: str


@dataclass(frozen=True)
class FoldCoexpression:
    """Co-expression masks of one fold (aggregates only, no RIDs).

    Attributes:
        rep: Repetition.
        outer: Outer fold.
        inner: Inner fold, or ``None`` on the outer level.
        n_train: Train rows the correlations used.
        train_sha256: :func:`train_matrix_sha256` of the train matrix.
        layout_sha256: :attr:`ExpertLayout.sha256`.
        base_seed: Global seed.
        n_constant: Assigned proteins constant on the train rows (never
            seeds; correlation 0 with every other protein).
        pc1_explained_variance: Share of train variance of the removed PC1
            (``resid`` variant), or ``None``.
        masks: The masks, in build order.
        seconds: Wall time per step.
    """

    rep: int
    outer: int
    inner: int | None
    n_train: int
    train_sha256: str
    layout_sha256: str
    base_seed: int
    n_constant: int
    pc1_explained_variance: float | None
    masks: tuple[CoexpMask, ...]
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def level(self) -> str:
        """``"outer"`` or ``"inner"``."""
        return "outer" if self.inner is None else "inner"

    def get(self, mask_id: str) -> CoexpMask:
        """The mask with this id.

        Raises:
            KeyError: If the fold has no such mask.
        """
        for item in self.masks:
            if item.mask_id == mask_id:
                return item
        raise KeyError(mask_id)


def coexp_mask_checks(
    mask: Any, layout: ExpertLayout, *, sized: bool
) -> dict[str, bool]:
    """The construction checks of one full-height co-expression mask.

    Returns:
        ``shape`` (``(n_rows, K)``; for ``hclust`` only the height),
        ``sizes_match`` (column sums equal the expert sizes; ``True`` when
        ``sized`` is false), ``dense_block_zero`` (every dense-block row is
        empty) and ``assigned_only`` (every connected row is assigned).
    """
    Mb = to_bool_mask(mask)
    shape_ok = Mb.shape[0] == layout.n_rows and (not sized or Mb.shape[1] == layout.K)
    sizes_ok = (not sized) or (
        Mb.shape[1] == layout.K
        and np.array_equal(Mb.sum(axis=0).astype(np.int64), layout.sizes)
    )
    degrees = Mb.sum(axis=1) if Mb.shape[0] == layout.n_rows else None
    dense_ok = degrees is not None and not bool(degrees[layout.unassigned].any())
    assigned_ok = degrees is not None and bool(
        np.isin(np.flatnonzero(degrees), layout.assigned).all()
    )
    return {
        "shape": bool(shape_ok),
        "sizes_match": bool(sizes_ok),
        "dense_block_zero": bool(dense_ok),
        "assigned_only": bool(assigned_ok),
    }


def _versions(versions: Iterable[int]) -> tuple[int, ...]:
    out = tuple(_check_version("primary", v) for v in versions)
    if not out:
        raise ValueError("versions is empty.")
    if len(set(out)) != len(out):
        raise ValueError("versions repeat.")
    return out


def _variants(variants: Iterable[str]) -> tuple[str, ...]:
    requested = tuple(variants)
    for variant in requested:
        _check_variant(variant)
    if not requested:
        raise ValueError("variants is empty.")
    if len(set(requested)) != len(requested):
        raise ValueError("variants repeat.")
    return tuple(v for v in VARIANTS if v in requested)


def build_fold_coexpression(
    X_train: pd.DataFrame,
    layout: ExpertLayout,
    *,
    rep: int,
    outer: int,
    inner: int | None,
    base_seed: int,
    versions: Iterable[int] = range(1, N_VERSIONS + 1),
    variants: Iterable[str] = ("primary",),
) -> FoldCoexpression:
    """Build the co-expression masks of one fold from its train matrix.

    Args:
        X_train: The fold's train matrix from the fold pipeline (z-scored,
            float32, all proteome columns in mask row order): outer train on
            the outer level, inner train on an inner fold. It is the only
            patient data read.
        layout: :class:`ExpertLayout` of the expert mask.
        rep: Repetition (1-based).
        outer: Outer fold.
        inner: Inner fold, or ``None``.
        base_seed: Global seed (``cfg.seed``).
        versions: Versions of the ``primary`` and ``resid`` variants.
        variants: Any of :data:`VARIANTS`.

    Returns:
        A :class:`FoldCoexpression` with, in order, the ``primary`` versions,
        the ``resid`` versions and the ``hclust`` mask (those requested).

    Raises:
        TypeError: If ``X_train`` is not a DataFrame.
        ValueError: On a contract violation (dtype, shape, NaN, fold, version,
            variant) or fewer non-constant assigned proteins than nodes.
        RuntimeError: If a built mask fails :func:`coexp_mask_checks`
            (a bug, never expected).
    """
    rep_, outer_, _ = _check_fold(rep, outer, inner)
    version_list = _versions(versions)
    variant_list = _variants(variants)
    values = _train_values(X_train, layout.n_rows)
    train_sha = train_matrix_sha256(X_train)
    X_assigned = values[:, layout.assigned]
    candidates = non_constant_columns(X_assigned)
    seconds: dict[str, float] = {}
    built: list[CoexpMask] = []

    def _add(variant: str, version: int | None, mask: BoolMatrix, seeds: Any) -> None:
        checks = coexp_mask_checks(mask, layout, sized=variant in SIZED_VARIANTS)
        if not all(checks.values()):
            failed = sorted(name for name, ok in checks.items() if not ok)
            raise RuntimeError(f"Co-expression mask failed its checks: {failed}.")
        key = coexp_key(
            train_sha256=train_sha,
            layout_sha256=layout.sha256,
            rep=rep_,
            outer=outer_,
            inner=inner,
            version=version,
            variant=variant,
            base_seed=base_seed,
        )
        built.append(
            CoexpMask(
                mask_id=coexp_mask_id(version, variant),
                variant=variant,
                version=version,
                mask=mask,
                seeds=seeds,
                key=key,
            )
        )

    def _seeded(abs_corr: npt.NDArray[np.float64], variant: str) -> None:
        t0 = time.perf_counter()
        for version in version_list:
            rng = coexp_rng(base_seed, rep_, outer_, inner, version)
            modules = coexpression_modules(
                abs_corr, layout.sizes, rng, candidates=candidates
            )
            full = embed_rows(modules.mask, layout.assigned, layout.n_rows)
            _add(variant, version, full, layout.assigned[modules.seeds])
        seconds[f"modules_{variant}"] = time.perf_counter() - t0

    # The clusters are computed while the primary correlations are in memory
    # (one p × p matrix at a time) and appended last.
    clusters: BoolMatrix | None = None
    if "primary" in variant_list or "hclust" in variant_list:
        t0 = time.perf_counter()
        abs_corr = np.abs(spearman_correlation(X_assigned))
        seconds["spearman"] = time.perf_counter() - t0
        if "primary" in variant_list:
            _seeded(abs_corr, "primary")
        if "hclust" in variant_list:
            t0 = time.perf_counter()
            clusters = embed_rows(
                hierarchical_modules(abs_corr, layout.K), layout.assigned, layout.n_rows
            )
            seconds["hclust"] = time.perf_counter() - t0
        del abs_corr

    pc1_share: float | None = None
    if "resid" in variant_list:
        t0 = time.perf_counter()
        pc1 = fit_remove_pc1(X_train)
        pc1_share = float(pc1.explained_variance_ratio)
        residuals = apply_remove_pc1(X_train, pc1).to_numpy(dtype=np.float64)
        resid_corr = np.abs(spearman_correlation(residuals[:, layout.assigned]))
        seconds["spearman_resid"] = time.perf_counter() - t0
        _seeded(resid_corr, "resid")
        del resid_corr

    if clusters is not None:
        _add("hclust", None, clusters, None)

    return FoldCoexpression(
        rep=rep_,
        outer=outer_,
        inner=None if inner is None else int(inner),
        n_train=int(values.shape[0]),
        train_sha256=train_sha,
        layout_sha256=layout.sha256,
        base_seed=int(base_seed),
        n_constant=int(layout.n_assigned - candidates.size),
        pc1_explained_variance=pc1_share,
        masks=tuple(built),
        seconds=seconds,
    )


# -----------------------------------------------------------------------------
# Cache.
# -----------------------------------------------------------------------------


def write_fold_masks(
    fold: FoldCoexpression, cache_dir: str | Path
) -> list[dict[str, Any]]:
    """Write every mask of a fold to the cache and return its manifest rows.

    Files are written with :func:`~tfm.data.masks.save_mask_npz`, so the same
    mask always gives the same bytes. The manifest itself is written by
    :func:`write_manifest`, once, by the process that collects every fold.
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for item in fold.masks:
        name = coexp_file_name(
            fold.rep, fold.outer, fold.inner, item.version, item.variant
        )
        digest = save_mask_npz(root / name, item.mask)
        degrees = item.mask.sum(axis=1)
        rows.append(
            {
                "file": name,
                "mask_id": item.mask_id,
                "variant": item.variant,
                "version": 0 if item.version is None else int(item.version),
                "rep": fold.rep,
                "outer": fold.outer,
                "inner": -1 if fold.inner is None else fold.inner,
                "level": fold.level,
                "key": item.key,
                "sha256": digest,
                "train_sha256": fold.train_sha256,
                "layout_sha256": fold.layout_sha256,
                "coexp_version": COEXP_VERSION,
                "base_seed": fold.base_seed,
                "n_rows": int(item.mask.shape[0]),
                "K": int(item.mask.shape[1]),
                "nnz": int(item.mask.sum()),
                "n_covered": int(np.count_nonzero(degrees)),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
            }
        )
    return rows


def read_manifest(cache_dir: str | Path) -> pd.DataFrame:
    """The cache manifest, or an empty frame with its columns if absent."""
    path = Path(cache_dir) / MANIFEST_NAME
    if not path.exists():
        return pd.DataFrame(columns=list(MANIFEST_COLUMNS))
    frame = pd.read_csv(path, dtype={"key": str, "sha256": str, "file": str})
    missing = [c for c in MANIFEST_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}.")
    return frame


def write_manifest(
    rows: Sequence[dict[str, Any]], cache_dir: str | Path, *, merge: bool = True
) -> pd.DataFrame:
    """Write ``manifest.csv``, keeping the other folds' rows when merging.

    Rows of the existing manifest whose file is not among ``rows`` are kept
    if ``merge`` (their files were not touched); the result is sorted by
    level, repetition, folds, variant and version. LF line endings.

    Returns:
        The manifest written.
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(list(rows), columns=list(MANIFEST_COLUMNS))
    if merge:
        old = read_manifest(root)
        old = old[~old["file"].isin(new["file"])]
        frame = pd.concat([old, new], ignore_index=True) if len(old) else new
    else:
        frame = new
    variant_order = {v: i for i, v in enumerate(VARIANTS)}
    frame = frame.assign(_variant=frame["variant"].map(variant_order))
    frame = frame.sort_values(
        ["rep", "outer", "inner", "_variant", "version"], kind="stable"
    ).drop(columns="_variant")
    frame = frame.reset_index(drop=True)
    tmp = root / f".{MANIFEST_NAME}.tmp"
    frame.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(root / MANIFEST_NAME)
    return frame


def load_cached_mask(
    cache_dir: str | Path,
    *,
    key: str,
    rep: int,
    outer: int,
    inner: int | None,
    version: int | None,
    variant: str,
    manifest: pd.DataFrame | None = None,
) -> tuple[sparse.csr_matrix | None, str]:
    """A cached mask if its key and sha256 match.

    Returns:
        ``(mask, "hit")``, or ``(None, reason)`` with the reason of the miss
        (no entry, key changed, file missing or changed).
    """
    root = Path(cache_dir)
    name = coexp_file_name(rep, outer, inner, version, variant)
    frame = read_manifest(root) if manifest is None else manifest
    rows = frame[frame["file"] == name]
    if rows.empty:
        return None, f"{name} is not in the manifest"
    row = rows.iloc[-1]
    if str(row["key"]) != key:
        return None, f"{name}: key changed (other inputs, seed or code version)"
    path = root / name
    if not path.exists():
        return None, f"{name}: file missing"
    if sha256_file(path) != str(row["sha256"]):
        return None, f"{name}: sha256 differs from the manifest"
    return sparse.csr_matrix(sparse.load_npz(path)), "hit"


def fold_coexpression_mask(
    X_train: pd.DataFrame,
    layout: ExpertLayout,
    *,
    rep: int,
    outer: int,
    inner: int | None,
    version: int | None,
    base_seed: int,
    variant: str = "primary",
    cache_dir: str | Path | None = None,
    on_miss: Literal["build", "raise"] = "build",
) -> sparse.csr_matrix:
    """The co-expression mask of one fold and version (the arms' entry point).

    With ``cache_dir`` the cached file is returned when its key (built from
    ``X_train`` itself, the layout, fold, version, variant and seed) and its
    sha256 match; otherwise the mask is built in memory from ``X_train``
    (``on_miss="build"``, logged) or :class:`LookupError` is raised
    (``on_miss="raise"``: for a machine that must use the masks built on
    another one). Both paths give the same mask on the machine that built the
    cache (``test_cached_mask_equals_fresh``). Nothing is written.

    Args:
        X_train: The fold's train matrix (outer train, or inner train for an
            inner fold), as for :func:`build_fold_coexpression`.
        layout: :class:`ExpertLayout`.
        rep: Repetition.
        outer: Outer fold.
        inner: Inner fold or ``None``.
        version: Version (``None`` for ``hclust``).
        base_seed: Global seed.
        variant: ``primary`` (default), ``resid`` or ``hclust``.
        cache_dir: ``data.outputs.coexp_dir``, or ``None`` to always build.
        on_miss: What to do when the cache has no valid entry.

    Returns:
        Boolean CSR matrix ``(n_rows, K)``, the format of the mask files.

    Raises:
        LookupError: On a cache miss with ``on_miss="raise"``.
    """
    if on_miss not in ("build", "raise"):
        raise ValueError(f"on_miss must be 'build' or 'raise'; got {on_miss!r}.")
    number = _check_version(variant, version)
    stored_version = None if variant == "hclust" else number
    if cache_dir is not None:
        key = coexp_key(
            train_sha256=train_matrix_sha256(X_train),
            layout_sha256=layout.sha256,
            rep=rep,
            outer=outer,
            inner=inner,
            version=stored_version,
            variant=variant,
            base_seed=base_seed,
        )
        cached, reason = load_cached_mask(
            cache_dir,
            key=key,
            rep=rep,
            outer=outer,
            inner=inner,
            version=stored_version,
            variant=variant,
        )
        if cached is not None:
            return cached
        if on_miss == "raise":
            raise LookupError(f"Co-expression cache miss: {reason}.")
        logger.info("Co-expression cache miss (%s); building in memory.", reason)
    fold = build_fold_coexpression(
        X_train,
        layout,
        rep=rep,
        outer=outer,
        inner=inner,
        base_seed=base_seed,
        versions=(TUNING_VERSION,) if stored_version is None else (stored_version,),
        variants=(variant,),
    )
    return sparse.csr_matrix(fold.masks[0].mask)
