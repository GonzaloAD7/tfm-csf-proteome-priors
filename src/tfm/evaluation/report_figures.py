"""Data behind the result figures.

Pure functions that turn the tables of the stability analysis, the contrasts
and the secondary metrics into what each figure draws; the drawing and the I/O
live in ``scripts/10_results_figures.py``. Nothing is fitted and every statistic
comes from :mod:`tfm.evaluation.contrasts` or
:mod:`tfm.evaluation.statistical`, never re-implemented.

* :func:`forest_rows` — the contrasts of the forest plot, with their 90% and
  95% intervals of the corrected t.
* :func:`randomization_values` — the statistic of the randomization test for
  the expert mask and each control mask (the primary randomization test).
* :func:`arm_interval` — C_w of an arm (or the mean over its masks) and the
  corrected-t interval of the mean per-fold C.
* :func:`calibration_by_bin` — the calibration groups of the five
  repetitions averaged group by group.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from tfm.evaluation.contrasts import (
    RandomizationResult,
    cw_all,
    cw_by_rep,
    randomization_test,
)
from tfm.evaluation.statistical import corrected_resampled_t

#: Interval columns of a contrast row.
INTERVAL_COLUMNS: tuple[str, ...] = (
    "d_bar",
    "ci90_low",
    "ci90_high",
    "ci95_low",
    "ci95_high",
)


def forest_rows(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    spec: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """The rows of the forest plot, in ``spec`` order.

    Args:
        primary: ``primary_contrasts.csv``, keyed by ``contrast``.
        secondary: ``secondary_contrasts.csv``, keyed by
            ``hypothesis``.
        spec: Each ``{"source": "primary" | "secondary", "key", "label",
            "role"}``.

    Returns:
        ``label``, ``role``, ``source``, ``key`` and :data:`INTERVAL_COLUMNS`.

    Raises:
        ValueError: If a key is missing, appears twice, or has no interval.
    """
    tables = {
        "primary": primary.set_index("contrast"),
        "secondary": secondary.set_index("hypothesis"),
    }
    rows = []
    for item in spec:
        source, key = str(item["source"]), str(item["key"])
        if source not in tables:
            raise ValueError(f"Unknown source {source!r}.")
        table = tables[source]
        if key not in table.index:
            raise ValueError(f"{key!r} is not in the {source} table.")
        found = table.loc[[key]]
        if len(found) != 1:
            raise ValueError(
                f"{key!r} appears {len(found)} times in the {source} table."
            )
        values = found.iloc[0]
        row: dict[str, Any] = {
            "label": str(item["label"]),
            "role": str(item.get("role", "")),
            "source": source,
            "key": key,
        }
        for column in INTERVAL_COLUMNS:
            row[column] = float(values[column])
        if not np.isfinite([row[c] for c in INTERVAL_COLUMNS]).all():
            raise ValueError(f"{key!r} has no interval.")
        rows.append(row)
    return pd.DataFrame(rows)


def randomization_values(
    table: pd.DataFrame,
    expert: str,
    controls: Sequence[str],
    reps: Sequence[int],
    stored: Mapping[str, Any] | None = None,
    tol: float = 1e-12,
) -> RandomizationResult:
    """The primary randomization test, recomputed for its figure.

    Args:
        table: Fold table of the arm.
        expert: Expert mask id.
        controls: Control mask ids.
        reps: Repetitions whose C_w is averaged.
        stored: The row of ``primary_contrasts.csv``; when given, the
            expert statistic, the count at or above and the p-value must
            equal it.
        tol: Tolerance of that check.

    Raises:
        RuntimeError: If the recomputed test differs from the stored one.
    """
    result = randomization_test(table, expert, controls, reps)
    if stored is not None:
        pairs = (
            ("rand_stat_expert", result.stat_expert),
            ("rand_n_at_or_above", float(result.n_at_or_above)),
            ("rand_n_controls", float(result.n_controls)),
            ("rand_p", result.p),
        )
        for key, value in pairs:
            if abs(float(stored[key]) - value) > tol:
                raise RuntimeError(
                    f"Randomization {key}: stored {stored[key]!r} != recomputed "
                    f"{value!r}."
                )
    return result


def arm_interval(table: pd.DataFrame, masks: Sequence[str]) -> dict[str, Any]:
    """C_w of an arm and the corrected-t interval of its mean per-fold C.

    The preregistered analysis defines intervals for differences between arms, not
    for one arm's C_w. As a description, the corrected resampled t (the
    machinery of the contrasts, ADR-0024) is applied to the 25 per-fold C of
    the arm, the mean over masks in each fold when there are several. Its
    centre is the mean per-fold C, which is close to C_w but not equal
    (C_w weights each fold by its comparable pairs); both are returned.

    Returns:
        ``n_masks``, ``n_folds``, ``c_w``, ``c_fold_mean``, ``se``,
        ``ci90_low``/``ci90_high``, ``ci95_low``/``ci95_high``,
        ``c_w_rep_min``/``c_w_rep_max``.
    """
    if not masks:
        raise ValueError("Need at least one mask.")
    per_mask = []
    for mask in masks:
        rows = table[table["mask_id"] == mask].set_index(["rep", "outer_fold"])
        per_mask.append(rows.sort_index())
    index = per_mask[0].index
    if any(not p.index.equals(index) for p in per_mask):
        raise ValueError("The masks do not hold the same folds.")
    c_fold = np.mean(
        [p["c_harrell"].to_numpy(dtype=np.float64) for p in per_mask], axis=0
    )
    n_train = float(per_mask[0]["n_train"].mean())
    n_test = float(per_mask[0]["n_test"].mean())
    ct = corrected_resampled_t(c_fold, n_train, n_test)
    by_rep = pd.concat([cw_by_rep(table, m) for m in masks], axis=1).mean(axis=1)
    return {
        "n_masks": len(masks),
        "n_folds": int(c_fold.size),
        "c_w": float(np.mean([cw_all(table, m) for m in masks])),
        "c_fold_mean": ct.estimate,
        "se": ct.se,
        "ci90_low": ct.ci90[0],
        "ci90_high": ct.ci90[1],
        "ci95_low": ct.ci95[0],
        "ci95_high": ct.ci95[1],
        "c_w_rep_min": float(by_rep.min()),
        "c_w_rep_max": float(by_rep.max()),
    }


def calibration_by_bin(groups: pd.DataFrame) -> pd.DataFrame:
    """Calibration groups averaged over the repetitions, group by group.

    Args:
        groups: ``secondary_metrics_calibration.csv``: one row per
            arm, mask set, repetition and group with ``pred_risk`` and
            ``obs_risk``.

    Returns:
        One row per (arm, masks, bin): ``pred_risk`` and ``obs_risk`` (means
        over repetitions), ``obs_min``, ``obs_max`` and ``n_reps``.
    """
    keys = ["arm", "masks", "bin"]
    out = groups.groupby(keys, sort=False).agg(
        pred_risk=("pred_risk", "mean"),
        obs_risk=("obs_risk", "mean"),
        obs_min=("obs_risk", "min"),
        obs_max=("obs_risk", "max"),
        n_reps=("rep", "nunique"),
    )
    return out.reset_index()
