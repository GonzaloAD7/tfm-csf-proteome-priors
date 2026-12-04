"""Panel data and summary table of the mask figure (outcome-free).

Pure functions over protein × node masks: node sizes, the degree histogram
with its strata, the share of the expert connections that each control
keeps, and the Jaccard index of the expert's overlapping node pairs in a
control. They read nothing; ``scripts/04d_mask_figures.py`` loads the mask
files (metadata only, built by ``scripts/05_build_masks.py``) and draws them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from tfm.data.masks import (
    compare_to_reference,
    degree_strata,
    gram_matrix,
    jaccard_matrix,
    mask_summary,
    node_sizes,
    protein_degrees,
    to_bool_mask,
)

__all__ = [
    "control_summary",
    "degree_histogram",
    "kept_fractions",
    "pair_jaccards",
    "strata_table",
    "summary_row",
]

FloatArray = npt.NDArray[np.float64]


def degree_histogram(mask: Any) -> pd.DataFrame:
    """Number of assigned proteins per degree (nodes per protein).

    Args:
        mask: Proteins × nodes mask, dense or sparse.

    Returns:
        Columns ``degree`` (ascending, >= 1) and ``n_proteins``. Proteins of
        degree 0 (the dense block) are left out.
    """
    degrees = protein_degrees(mask)
    values, counts = np.unique(degrees[degrees > 0], return_counts=True)
    return pd.DataFrame(
        {"degree": values.astype(int), "n_proteins": counts.astype(int)}
    )


def strata_table(mask: Any, min_size: int | None) -> pd.DataFrame:
    """The degree strata of the permutation control (ADR-0021 item 1).

    Uses :func:`tfm.data.masks.degree_strata`, the same function that built
    the control masks.

    Args:
        mask: Proteins × nodes mask.
        min_size: Minimum proteins per stratum (200 for the primary control,
            1 for the strict one, ``None`` for the uniform one).

    Returns:
        One row per stratum: ``stratum`` (1-based), ``degree_min``,
        ``degree_max`` and ``n_proteins``.
    """
    degrees = protein_degrees(mask)
    rows = []
    for k, idx in enumerate(degree_strata(degrees, min_size), start=1):
        d = degrees[idx]
        rows.append(
            {
                "stratum": k,
                "degree_min": int(d.min()),
                "degree_max": int(d.max()),
                "n_proteins": int(idx.size),
            }
        )
    return pd.DataFrame(
        rows, columns=["stratum", "degree_min", "degree_max", "n_proteins"]
    )


def kept_fractions(reference: Any, controls: Iterable[Any]) -> FloatArray:
    """Share of the reference connections that each control mask keeps.

    Args:
        reference: Expert mask, proteins × nodes.
        controls: Control masks with the same shape and node order.

    Returns:
        One fraction per control, in input order.

    Raises:
        ValueError: If a control's shape differs or the reference is empty.
    """
    ref = to_bool_mask(reference)
    total = int(ref.sum())
    if total == 0:
        raise ValueError("The reference mask has no connection.")
    out = []
    for control in controls:
        ctl = to_bool_mask(control)
        if ctl.shape != ref.shape:
            raise ValueError(f"Shape mismatch: {ref.shape} vs {ctl.shape}.")
        out.append(float((ref & ctl).sum()) / total)
    return np.asarray(out, dtype=np.float64)


def pair_jaccards(
    reference: Any, other: Any, threshold: float
) -> tuple[FloatArray, FloatArray]:
    """Jaccard of the reference's overlapping node pairs, in both masks.

    The pairs are those with Jaccard strictly above ``threshold`` in the
    reference (as in the mask-building audit). A row permutation keeps every pair's
    Jaccard (MᵀM is unchanged); Curveball does not.

    Args:
        reference: Expert mask.
        other: Control mask with the same shape and node order.
        threshold: Jaccard threshold for selecting the reference pairs.

    Returns:
        ``(x, y)``: the pairs' Jaccard in the reference and in ``other``.

    Raises:
        ValueError: If the shapes differ.
    """
    ref = to_bool_mask(reference)
    ctl = to_bool_mask(other)
    if ref.shape != ctl.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {ctl.shape}.")
    jac_ref = jaccard_matrix(ref)
    a, b = np.nonzero(np.triu(jac_ref > threshold, k=1))
    jac_ctl = jaccard_matrix(ctl)
    return (
        np.asarray(jac_ref[a, b], dtype=np.float64),
        np.asarray(jac_ctl[a, b], dtype=np.float64),
    )


def summary_row(name: str, mask: Any, jaccard_threshold: float) -> dict[str, Any]:
    """Headline numbers of one mask (:func:`tfm.data.masks.mask_summary`)."""
    summary = mask_summary(mask, jaccard_threshold=jaccard_threshold)
    sizes = node_sizes(mask)
    row: dict[str, Any] = {"mask": name, "n_masks": 1}
    row.update(summary)
    row["n_pairs_jaccard_gt"] = int(summary["n_pairs_jaccard_gt"])
    row["n_nodes_lt5"] = int((sizes < 5).sum())
    return row


def control_summary(
    name: str,
    reference: Any,
    controls: Mapping[str, Any],
    jaccard_threshold: float,
    n_strata: int | None,
) -> tuple[dict[str, Any], FloatArray]:
    """Summary of a family of control masks against the expert mask.

    Args:
        name: Family name (``perm``, ``perm_strict``, …).
        reference: Expert mask.
        controls: Mask name → control mask, all of the family.
        jaccard_threshold: Threshold for the reference's overlapping pairs.
        n_strata: Number of degree strata of the family, if any.

    Returns:
        The summary row: ``mask``, ``n_masks``, ``n_strata``, mean/sd/min/max
        of the share of expert connections kept (``frac_kept_*``), mean of
        the mean absolute degree change, the number of masks with MᵀM equal
        to the expert's (``n_gram_equal``) and the largest Jaccard that a
        reference pair with Jaccard above the threshold reaches in any mask
        (``pairs_max_jaccard``); and the per-mask shares kept, in input
        order.
    """
    ref = to_bool_mask(reference)
    gram_ref = gram_matrix(ref)
    jac_ref = jaccard_matrix(ref)
    a, b = np.nonzero(np.triu(jac_ref > jaccard_threshold, k=1))
    pairs = np.column_stack([a, b]).astype(np.int64)
    rows = [
        compare_to_reference(ref, m, reference_pairs=pairs, reference_gram=gram_ref)
        for m in controls.values()
    ]
    frac = np.asarray([r["frac_kept"] for r in rows], dtype=np.float64)
    row = {
        "mask": name,
        "n_masks": len(rows),
        "n_strata": n_strata,
        "frac_kept_mean": float(frac.mean()),
        "frac_kept_sd": float(frac.std(ddof=1)) if frac.size > 1 else float("nan"),
        "frac_kept_min": float(frac.min()),
        "frac_kept_max": float(frac.max()),
        "mean_abs_degree_change": float(
            np.mean([r["mean_abs_degree_change"] for r in rows])
        ),
        "n_gram_equal": int(sum(r["gram_equal"] for r in rows)),
        "pairs_max_jaccard": float(max(r["pairs_max_jaccard"] for r in rows)),
    }
    return row, frac
