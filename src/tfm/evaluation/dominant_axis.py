"""Dominant-axis diagnostic of the CSF proteome (outcome-free).

Before any model is trained, measure whether a common axis runs through the
proteome, because it would make Δ_bio ≈ 0 the expected result. On each
training fold (z-scored by the fold pipeline) the diagnostic reports:

* the share of train variance carried by PC1 to PC5;
* |corr(PC1, log tau)| and |corr(PC1, log pTau181)| (Pearson, CSF Elecsys);
* for each mask (expert and controls), the absolute correlation between each
  node's score (the mean z-score of its proteins) and PC1;
* the coherence h_j of each node: the share of the variance of its own
  proteins that their first principal component carries (the h_j that H4
  adjusts for).

Everything here is computed from train rows only and never reads the outcome:
:func:`read_csf_biomarkers` reads ``RID`` and the two biomarker columns of the
covariates table, and refuses any column whose name looks like an outcome
(event, time, conversion, diagnosis change, follow-up, censoring). The
diagnostic is the only analysis of the real proteome allowed before G0
(ADR-0017, ADR-0028).

Functions are pure (arrays in, arrays out) except :func:`read_csf_biomarkers`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

FloatArray = npt.NDArray[np.float64]

ID_COLUMN = "RID"
# CSF Elecsys biomarkers correlated with PC1 (`covariates_baseline.parquet`).
BIOMARKER_COLUMNS: tuple[str, ...] = ("ttau", "ptau181")
# Substrings (lower case) that mark a column as outcome-derived. Used to refuse
# such columns in `read_csf_biomarkers` and by `test_dominant_axis_reads_no_outcome`.
OUTCOME_MARKERS: tuple[str, ...] = (
    "event",
    "time",
    "conver",
    "dx",
    "censor",
    "followup",
    "follow_up",
    "revers",
)
QUARTILES: tuple[float, float, float] = (25.0, 50.0, 75.0)


def is_outcome_column(name: str) -> bool:
    """Whether a column name looks outcome-derived (see :data:`OUTCOME_MARKERS`).

    Args:
        name: Column name.

    Returns:
        ``True`` if the lower-cased name contains any outcome marker.
    """
    lowered = str(name).lower()
    return any(marker in lowered for marker in OUTCOME_MARKERS)


def read_csf_biomarkers(
    path: str | Path, columns: Sequence[str] = BIOMARKER_COLUMNS
) -> pd.DataFrame:
    """Read only ``RID`` and the CSF biomarker columns of the covariates table.

    The parquet reader is given the explicit column list, so no other column of
    the file (outcome or not) is loaded.

    Args:
        path: ``covariates_baseline.parquet``.
        columns: Biomarker columns to read.

    Returns:
        Float64 frame indexed by ``RID``, one column per biomarker.

    Raises:
        ValueError: If a requested column looks outcome-derived, if ``RID`` is
            duplicated, or if a biomarker has missing or non-positive values
            (the diagnostic takes their logarithm).
    """
    requested = [str(c) for c in columns]
    flagged = [c for c in requested if is_outcome_column(c)]
    if flagged:
        raise ValueError(
            f"read_csf_biomarkers refuses outcome-like columns {flagged}: the "
            "dominant-axis diagnostic is outcome-free (pre-G0)."
        )
    frame = pd.read_parquet(Path(path), columns=[ID_COLUMN, *requested])
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"{int(frame[ID_COLUMN].duplicated().sum())} duplicated {ID_COLUMN} "
            "values in the covariates table."
        )
    out = frame.set_index(ID_COLUMN)[requested].astype(np.float64)
    n_missing = int(out.isna().to_numpy().sum())
    if n_missing:
        raise ValueError(
            f"{n_missing} missing biomarker values in {requested}; the diagnostic "
            "needs every value."
        )
    n_nonpositive = int((out.to_numpy() <= 0.0).sum())
    if n_nonpositive:
        raise ValueError(
            f"{n_nonpositive} non-positive biomarker values; their log is undefined."
        )
    return out


def log_biomarkers_for(rids: Sequence[int], biomarkers: pd.DataFrame) -> pd.DataFrame:
    """Natural log of the biomarkers, in the order of ``rids``.

    Args:
        rids: Train RIDs of the fold, in row order of the fold matrix.
        biomarkers: Output of :func:`read_csf_biomarkers`.

    Returns:
        Frame indexed by ``rids``.

    Raises:
        KeyError: If some RIDs have no biomarker row (the count, never the RIDs).
    """
    index = pd.Index([int(r) for r in rids])
    missing = index.difference(biomarkers.index)
    if len(missing):
        raise KeyError(
            f"{len(missing)} of {len(index)} fold RIDs have no biomarker row."
        )
    return pd.DataFrame(
        np.log(biomarkers.loc[index].to_numpy(dtype=np.float64)),
        index=index,
        columns=biomarkers.columns,
    )


def _as_finite_matrix(X: npt.ArrayLike, name: str) -> FloatArray:
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"{name} must be 2-D; got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return values


@dataclass(frozen=True)
class PrincipalAxes:
    """Leading principal components of a train matrix.

    Attributes:
        explained_variance_ratio: Share of the total variance of the centered
            matrix carried by each of the first ``n_components`` components.
        pc1_scores: Score of each row on PC1 (centered rows times ``v``).
        pc1_loadings: Unit-norm PC1 direction ``v``; its sign is fixed so that
            the largest-magnitude loading is positive (as in
            :func:`tfm.data.preprocessing.fit_remove_pc1`).
    """

    explained_variance_ratio: FloatArray
    pc1_scores: FloatArray
    pc1_loadings: FloatArray


def principal_axes(X: npt.ArrayLike, n_components: int) -> PrincipalAxes:
    """PCA of a train matrix by economy SVD of its centered columns.

    Args:
        X: Train matrix, shape ``(n_rows, n_columns)``, NaN-free.
        n_components: Number of leading components whose variance share is
            returned.

    Returns:
        The :class:`PrincipalAxes`.

    Raises:
        ValueError: If ``X`` is not a finite 2-D matrix, has zero variance, or
            ``n_components`` is not in ``[1, min(n_rows, n_columns)]``.
    """
    values = _as_finite_matrix(X, "X")
    n_max = min(values.shape)
    if not 1 <= n_components <= n_max:
        raise ValueError(f"n_components must be in [1, {n_max}]; got {n_components}.")
    centered = values - values.mean(axis=0)
    total = float(np.sum(centered**2))
    if total <= 0.0:
        raise ValueError("X has zero variance; principal components are undefined.")
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    v = np.array(vt[0], dtype=np.float64)
    if v[int(np.argmax(np.abs(v)))] < 0.0:
        v = -v
    return PrincipalAxes(
        explained_variance_ratio=np.asarray(
            singular[:n_components] ** 2 / total, dtype=np.float64
        ),
        pc1_scores=np.asarray(centered @ v, dtype=np.float64),
        pc1_loadings=v,
    )


def abs_pearson(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Absolute Pearson correlation of two vectors (PC1 has no sign).

    Raises:
        ValueError: If the lengths differ or either vector is constant.
    """
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"Length mismatch: {x.size} vs {y.size}.")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= 0.0:
        raise ValueError("abs_pearson: a constant vector has no correlation.")
    return abs(float(xc @ yc) / denom)


def _mask_csc(mask: Any, n_columns: int) -> sp.csc_matrix:
    M = sp.csc_matrix(mask, dtype=np.float64)
    M.eliminate_zeros()
    M.sort_indices()
    if M.shape[0] != n_columns:
        raise ValueError(
            f"Mask has {M.shape[0]} rows but the matrix has {n_columns} columns; "
            "mask rows must follow the proteome column order."
        )
    if (M.data != 1.0).any():
        raise ValueError("Mask must be boolean (0/1 entries).")
    sizes = np.diff(M.indptr)
    if (sizes == 0).any():
        raise ValueError(f"{int((sizes == 0).sum())} mask nodes have no protein.")
    return M


def node_scores(X: npt.ArrayLike, mask: Any) -> FloatArray:
    """Score of each node: the mean of its proteins' values in each row.

    Args:
        X: Matrix ``(n_rows, n_proteins)`` (z-scored train fold).
        mask: Boolean ``(n_proteins, K)`` matrix, dense or sparse.

    Returns:
        ``(n_rows, K)`` node scores.
    """
    values = _as_finite_matrix(X, "X")
    M = _mask_csc(mask, values.shape[1])
    sizes = np.diff(M.indptr).astype(np.float64)
    return np.asarray(M.T.dot(values.T).T / sizes, dtype=np.float64)


def node_pc1_abs_corr(
    X: npt.ArrayLike, mask: Any, pc1_scores: npt.ArrayLike
) -> FloatArray:
    """|Pearson correlation| between each node's score and PC1.

    Args:
        X: Matrix ``(n_rows, n_proteins)``.
        mask: Boolean ``(n_proteins, K)`` matrix.
        pc1_scores: PC1 score of each row (:attr:`PrincipalAxes.pc1_scores`).

    Returns:
        ``(K,)`` absolute correlations.

    Raises:
        ValueError: If ``pc1_scores`` does not match the rows, or a node score
            or PC1 is constant.
    """
    scores = node_scores(X, mask)
    p = np.asarray(pc1_scores, dtype=np.float64).ravel()
    if p.size != scores.shape[0]:
        raise ValueError(f"pc1_scores has {p.size} rows; X has {scores.shape[0]}.")
    centered = scores - scores.mean(axis=0)
    pc = p - p.mean()
    norms = np.linalg.norm(centered, axis=0) * float(np.linalg.norm(pc))
    if (norms <= 0.0).any():
        raise ValueError(f"{int((norms <= 0.0).sum())} constant node scores or PC1.")
    return np.asarray(np.abs(centered.T @ pc) / norms, dtype=np.float64)


def node_coherence(X: npt.ArrayLike, mask: Any) -> FloatArray:
    """Coherence h_j of each node: variance share of its proteins' own PC1.

    ``h_j = σ₁²(X_Pj) / Σ_l σ_l²(X_Pj)`` on the column-centered submatrix of
    the node's proteins. A
    single-protein node has coherence 1.

    Args:
        X: Matrix ``(n_rows, n_proteins)`` (z-scored train fold).
        mask: Boolean ``(n_proteins, K)`` matrix.

    Returns:
        ``(K,)`` coherences in ``(0, 1]``.

    Raises:
        ValueError: If a node's proteins have zero total variance.
    """
    values = _as_finite_matrix(X, "X")
    M = _mask_csc(mask, values.shape[1])
    out = np.empty(M.shape[1], dtype=np.float64)
    for j in range(M.shape[1]):
        idx = M.indices[M.indptr[j] : M.indptr[j + 1]]
        sub = values[:, idx]
        sub = sub - sub.mean(axis=0)
        singular = np.linalg.svd(sub, compute_uv=False)
        total = float(np.sum(singular**2))
        if total <= 0.0:
            raise ValueError(f"Node {j} has zero variance over its proteins.")
        out[j] = float(singular[0] ** 2) / total
    return out


def summarize_nodes(
    values: npt.ArrayLike, threshold: float | None = None
) -> dict[str, float]:
    """Quartiles (and optionally the share above ``threshold``) of node values.

    Args:
        values: Node-level values (pooled over masks if several).
        threshold: If given, also return ``frac_gt`` = share of values above it.

    Returns:
        ``{"q25", "q50", "q75"[, "frac_gt"]}`` (numpy's linear interpolation).
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError("summarize_nodes needs a non-empty finite vector.")
    q = np.percentile(v, QUARTILES)
    out = {"q25": float(q[0]), "q50": float(q[1]), "q75": float(q[2])}
    if threshold is not None:
        out["frac_gt"] = float(np.mean(v > threshold))
    return out


@dataclass(frozen=True)
class FoldDiagnostic:
    """Dominant-axis diagnostic of one training fold.

    Attributes:
        n_train: Train rows.
        explained_variance_ratio: Variance share of PC1 … PCn.
        abs_r: Biomarker → |corr(PC1, log biomarker)|.
        node_pc1: Mask name → ``(K,)`` |corr(node score, PC1)|.
        coherence: Mask name → ``(K,)`` node coherence.
    """

    n_train: int
    explained_variance_ratio: FloatArray
    abs_r: dict[str, float]
    node_pc1: dict[str, FloatArray] = field(default_factory=dict)
    coherence: dict[str, FloatArray] = field(default_factory=dict)


def fold_dominant_axis(
    X_train: pd.DataFrame,
    log_biomarkers: pd.DataFrame,
    masks: Mapping[str, Any],
    *,
    n_components: int,
) -> FoldDiagnostic:
    """Run the diagnostic on one z-scored training fold.

    Args:
        X_train: Train matrix of the fold (rows = train RIDs, columns in the
            ``somascan_log2`` order that the masks' rows follow).
        log_biomarkers: Log biomarkers indexed by the same RIDs, in the same
            order (:func:`log_biomarkers_for`).
        masks: Mask name → boolean ``(n_proteins, K)`` matrix.
        n_components: Leading components whose variance share is reported.

    Returns:
        The :class:`FoldDiagnostic`.

    Raises:
        ValueError: If the biomarker rows do not match the train rows.
    """
    if not log_biomarkers.index.equals(pd.Index(X_train.index)):
        raise ValueError(
            "log_biomarkers must be indexed by the train RIDs in row order of X_train."
        )
    values = X_train.to_numpy(dtype=np.float64)
    axes = principal_axes(values, n_components)
    abs_r = {
        str(col): abs_pearson(axes.pc1_scores, log_biomarkers[col].to_numpy())
        for col in log_biomarkers.columns
    }
    node_pc1: dict[str, FloatArray] = {}
    coherence: dict[str, FloatArray] = {}
    for name, mask in masks.items():
        node_pc1[name] = node_pc1_abs_corr(values, mask, axes.pc1_scores)
        coherence[name] = node_coherence(values, mask)
    return FoldDiagnostic(
        n_train=int(values.shape[0]),
        explained_variance_ratio=axes.explained_variance_ratio,
        abs_r=abs_r,
        node_pc1=node_pc1,
        coherence=coherence,
    )


def diagnostic_rows(
    diag: FoldDiagnostic,
    groups: Mapping[str, Sequence[str]],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    """One summary row per mask group (a single mask or a pooled set).

    Every row repeats the fold-level values (variance shares and |r|); the
    node-level quartiles pool the nodes of every mask in the group (for the
    permuted controls, ``5 × K`` nodes).

    Args:
        diag: Output of :func:`fold_dominant_axis`.
        groups: Row label → mask names to pool (each must be in ``diag``).
        threshold: |corr| threshold for ``node_pc1_frac_gt``.

    Returns:
        A list of flat dicts (aggregates only, no RIDs).
    """
    base: dict[str, Any] = {"n_train": diag.n_train}
    for k, share in enumerate(diag.explained_variance_ratio, start=1):
        base[f"var_pc{k}"] = float(share)
    for name, r in diag.abs_r.items():
        base[f"abs_r_log_{name}"] = float(r)
    rows: list[dict[str, Any]] = []
    for label, names in groups.items():
        missing = [n for n in names if n not in diag.node_pc1]
        if not names or missing:
            raise KeyError(f"Group {label!r}: masks {missing or names} not computed.")
        corr = np.concatenate([diag.node_pc1[n] for n in names])
        coh = np.concatenate([diag.coherence[n] for n in names])
        c = summarize_nodes(corr, threshold)
        h = summarize_nodes(coh)
        rows.append(
            {
                **base,
                "mask": label,
                "n_masks": len(names),
                "n_nodes": int(corr.size),
                "node_pc1_q25": c["q25"],
                "node_pc1_q50": c["q50"],
                "node_pc1_q75": c["q75"],
                "node_pc1_frac_gt": c["frac_gt"],
                "coherence_q25": h["q25"],
                "coherence_q50": h["q50"],
                "coherence_q75": h["q75"],
            }
        )
    return rows
