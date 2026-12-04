"""Summaries of an arm's prediction store.

Two descriptive tables computed from the files that
:func:`tfm.training.nested_cv.run_nested_cv` writes, with no inference (the
contrasts go through :mod:`tfm.evaluation.statistical`):

* :func:`summarize_fold_table` condenses a per-fold table into one row per
  repetition and one for all the folds together: the within-fold C-index C_w
  (ADR-0024 item 3) and the fold means of the secondary metrics.
* :func:`pooled_vs_within` explains the gap between C_w and the rank-pooled
  C-index of the clinical reference. In one repetition every patient is
  predicted once, so the pairs of the pooled C split exactly into pairs of two
  patients of the same fold (those of C_w) and pairs of two patients of
  different folds, whose risks come from two different models:

      C_pooled = w · C_w + (1 − w) · C_between,   w = share of within-fold pairs

  The function reports the three values and w, plus two diagnostics of the
  reason: how much the spread of the risk differs between the folds
  (``risk_sd_ratio``) and the pooled C once every fold's risks are put on a
  common scale (``c_pooled_scaled``).

Both return aggregates only (no participant-level value).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tfm.evaluation.metrics import concordance_by_fold, concordance_counts

#: ``rep`` label of the row that covers every fold of the table.
ALL_REPS: str = "all"
#: Secondary metrics of a fold table that are averaged over folds.
FOLD_MEAN_METRICS: tuple[str, ...] = ("uno_c", "auc_24", "auc_36")

FOLD_SUMMARY_COLUMNS: tuple[str, ...] = (
    "mask_id",
    "rep",
    "n_folds",
    "n_comparable",
    "c_w",
    "c_fold_mean",
    "c_fold_min",
    "c_fold_max",
    *FOLD_MEAN_METRICS,
    "n_not_estimable",
)
POOLED_COLUMNS: tuple[str, ...] = (
    "rep",
    "n_patients",
    "n_folds",
    "n_comparable_within",
    "n_comparable_pooled",
    "share_within",
    "c_w",
    "c_between",
    "c_pooled",
    "risk_sd_ratio",
    "c_pooled_scaled",
)


def _summary_row(mask_id: str, rep: str, rows: pd.DataFrame) -> dict[str, object]:
    n_comparable = int(rows["n_comparable"].sum())
    if n_comparable <= 0:
        raise ValueError(f"mask {mask_id!r}, rep {rep}: no comparable pair.")
    c_fold = rows["c_harrell"].to_numpy(dtype=np.float64)
    out: dict[str, object] = {
        "mask_id": mask_id,
        "rep": rep,
        "n_folds": int(len(rows)),
        "n_comparable": n_comparable,
        "c_w": float(rows["n_concordant"].sum()) / n_comparable,
        "c_fold_mean": float(np.nanmean(c_fold)),
        "c_fold_min": float(np.nanmin(c_fold)),
        "c_fold_max": float(np.nanmax(c_fold)),
    }
    n_missing = int(np.isnan(c_fold).sum())
    for metric in FOLD_MEAN_METRICS:
        values = rows[metric].to_numpy(dtype=np.float64)
        n_missing += int(np.isnan(values).sum())
        out[metric] = (
            float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
        )
    out["n_not_estimable"] = n_missing
    return out


def summarize_fold_table(table: pd.DataFrame) -> pd.DataFrame:
    """C_w and mean secondary metrics per repetition and over every fold.

    Args:
        table: A fold table of one arm
            (:func:`tfm.training.nested_cv.read_fold_table`): columns ``rep``,
            ``outer_fold``, ``mask_id``, ``c_harrell``, ``n_concordant``,
            ``n_comparable``, ``uno_c``, ``auc_24`` and ``auc_36``.

    Returns:
        For each mask, one row per repetition (``rep`` as a string) and one
        with ``rep == "all"`` for all its folds, with the columns of
        :data:`FOLD_SUMMARY_COLUMNS`: ``c_w`` is Σ concordant / Σ comparable
        over the rows; ``c_fold_mean``, ``c_fold_min`` and ``c_fold_max``
        describe the per-fold Harrell C; ``uno_c``, ``auc_24`` and ``auc_36``
        are means over the folds where the metric could be estimated, and
        ``n_not_estimable`` counts the fold metrics that could not.

    Raises:
        ValueError: If the table is empty, repeats a fold, or a group has no
            comparable pair.
    """
    if table.empty:
        raise ValueError("The fold table is empty.")
    n_repeated = int(table.duplicated(["rep", "outer_fold", "mask_id"]).sum())
    if n_repeated:
        raise ValueError(f"The fold table repeats {n_repeated} folds.")
    rows: list[dict[str, object]] = []
    for mask_id, by_mask in table.groupby("mask_id", sort=True):
        for rep, by_rep in by_mask.groupby("rep", sort=True):
            rows.append(_summary_row(str(mask_id), str(int(rep)), by_rep))
        rows.append(_summary_row(str(mask_id), ALL_REPS, by_mask))
    return pd.DataFrame(rows)[list(FOLD_SUMMARY_COLUMNS)]


def pooled_vs_within(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Per repetition: C_w, the rank-pooled C and the C of between-fold pairs.

    Args:
        predictions: Stored outer-test predictions of **one mask and one
            seed** (normally ``seed == -1``): columns ``rep``, ``outer_fold``,
            ``RID`` and ``risk``.
        labels: Index ``RID`` with ``time`` and ``event``
            (``CohortData.labels``).

    Returns:
        One row per repetition with the columns of :data:`POOLED_COLUMNS`.
        ``c_pooled`` is Harrell's C over all the predictions of the
        repetition (the rank-pooled aggregate), ``c_w`` uses the pairs inside
        each fold, ``c_between`` the remaining pairs, and ``share_within`` is
        the fraction of the pooled comparable pairs that are within a fold.
        ``c_between`` is NaN if every comparable pair is within a fold.
        ``risk_sd_ratio`` is the largest over the smallest standard deviation
        of the risk among the folds (NaN if a fold has constant risks), and
        ``c_pooled_scaled`` is the pooled C after standardizing the risk
        inside each fold (mean 0, sd 1, from the predictions alone): a
        diagnostic of how much of ``c_pooled − c_w`` is the scale of each
        fold's model, not a performance estimate.

    Raises:
        ValueError: If a patient is predicted more than once in a repetition,
            has no label, or a repetition has no within-fold comparable pair.
    """
    if predictions.empty:
        raise ValueError("No predictions to summarize.")
    n_unlabelled = int((~predictions["RID"].isin(labels.index)).sum())
    if n_unlabelled:
        raise ValueError(f"{n_unlabelled} predictions are for patients without labels.")
    n_repeated = int(predictions.duplicated(["rep", "RID"]).sum())
    if n_repeated:
        raise ValueError(
            f"{n_repeated} predictions repeat a patient inside a repetition: pass "
            "the rows of one mask and one seed."
        )
    rows: list[dict[str, object]] = []
    for rep, group in predictions.groupby("rep", sort=True):
        outcome = labels.loc[group["RID"].to_numpy()]
        time = outcome["time"].to_numpy(dtype=np.float64)
        event = outcome["event"].to_numpy(dtype=np.bool_)
        risk = group["risk"].to_numpy(dtype=np.float64)
        by_fold = concordance_by_fold(time, event, risk, group["outer_fold"].to_numpy())
        conc_within = float(by_fold["n_concordant"].sum())
        comp_within = int(by_fold["n_comparable"].sum())
        conc_pooled, comp_pooled = concordance_counts(time, event, risk)
        if comp_within <= 0:
            raise ValueError(f"Repetition {rep}: no within-fold comparable pair.")
        comp_between = comp_pooled - comp_within
        by_fold_risk = group.groupby("outer_fold")["risk"]
        fold_mean = by_fold_risk.transform("mean").to_numpy(dtype=np.float64)
        fold_sd = by_fold_risk.transform(lambda r: r.std(ddof=0)).to_numpy(
            dtype=np.float64
        )
        varies = fold_sd > 0
        scaled = np.where(varies, (risk - fold_mean) / np.where(varies, fold_sd, 1), 0)
        conc_scaled, _ = concordance_counts(time, event, scaled)
        rows.append(
            {
                "rep": int(rep),
                "n_patients": int(len(group)),
                "n_folds": int(len(by_fold)),
                "n_comparable_within": comp_within,
                "n_comparable_pooled": int(comp_pooled),
                "share_within": comp_within / comp_pooled,
                "c_w": conc_within / comp_within,
                "c_between": (
                    (conc_pooled - conc_within) / comp_between
                    if comp_between > 0
                    else float("nan")
                ),
                "c_pooled": conc_pooled / comp_pooled,
                "risk_sd_ratio": (
                    float(fold_sd.max() / fold_sd.min())
                    if bool(varies.all())
                    else float("nan")
                ),
                "c_pooled_scaled": conc_scaled / comp_pooled,
            }
        )
    return pd.DataFrame(rows)[list(POOLED_COLUMNS)]
