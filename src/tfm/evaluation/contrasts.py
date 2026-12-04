"""Paired contrasts between arms over the repeated nested CV.

Pure functions that turn the per-fold tables and the predictions of the
prediction store into the quantities of the preregistered analysis
(ADR-0024, ADR-0025):

* :func:`fold_differences` — d_j = C_j(A) − mean over the comparator masks of
  C_j(B) on each outer fold j, the mean of C-indices and never the C-index of
  averaged predictions. It refuses folds that are missing or whose sizes
  differ between the two stores (both must come from the same splits).
* :func:`contrast_statistics` — the corrected resampled t (ADR-0024) and the
  decision rules of the contrast's kind: ``"h1"`` (TOST with each margin,
  superiority, the one-sided 95% upper bound and the reading table of
  :func:`tfm.evaluation.statistical.classify_h1`), ``"noninferiority"`` (H3)
  or ``"descriptive"`` (intervals only: Δ_práctico and the gradient-boosting
  contrasts).
* :func:`randomization_test` — the mask randomization test, with C_w of each
  mask averaged over the given repetitions (ADR-0025).
* :func:`bootstrap_contrast` — the paired, fold-stratified bootstrap of the
  difference in C_w (comparison only).
* :func:`cw_by_rep`, :func:`arm_summary` — C_w of an arm per repetition and
  over every fold.
* :func:`store_identities`, :func:`check_shared_identity` — the stores of a
  contrast must share data and metric settings.

For the secondary contrasts:

* :func:`reverse_differences`, :func:`reverse_bootstrap` — turn a contrast
  computed as A − B into B − A. H2 averages its 10 co-expression versions,
  which are the many-mask side, so it is computed as expert − mean of the
  versions (the form :func:`fold_differences` and the bootstrap accept) and
  then reversed into Δ_datos = mean of the versions − expert.
* :func:`h4_summary` — reads the mask-level p-value of H4 that the stability
  analysis stored, and checks it against the residuals T in the same table.
* :func:`holm_family` — Holm within one family with each hypothesis's own
  decision rule on its adjusted p-value.

Everything returned is an aggregate (no participant-level value).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tfm.evaluation.metrics import FloatArray
from tfm.evaluation.statistical import (
    ALPHA,
    N_BOOT,
    classify_h1,
    corrected_resampled_t,
    holm,
    noninferiority,
    paired_bootstrap_cw,
    randomization_p,
    superiority,
    tost,
    upper_bound,
)

#: Keys of an outer fold in the fold tables and the predictions.
FOLD_KEYS: tuple[str, str] = ("rep", "outer_fold")
#: Preregistered margins: m = 0.03 decides, ±0.02 is also read (ADR-0025).
MARGINS: tuple[float, ...] = (0.03, 0.02)
#: Kinds of contrast and the rules each one applies.
KINDS: tuple[str, ...] = ("h1", "noninferiority", "descriptive")
#: ``seed`` of the stored risk that every metric is computed on.
SEED_AVERAGE: int = -1
#: Identity keys that every store of a contrast must share.
SHARED_IDENTITY: tuple[str, ...] = (
    "data_fingerprint",
    "uno_tau_days",
    "auc_days",
    "base_seed",
    "remove_pc1",
    "runner_version",
)
#: How each decision rule reads an adjusted p-value (ADR-0025):
#: ``"lt"`` concludes when p < α (H2 "as H3", H5 "95% CI above 0"), ``"le"``
#: when p ≤ α (H4).
P_RULES: tuple[str, ...] = ("lt", "le")


@dataclass(frozen=True)
class ContrastSpec:
    """One paired contrast A − B.

    Attributes:
        name: Identifier (``h1_pae_cox``, ``h3``, …).
        hypothesis: ``"H1"``, ``"H3"`` or ``"-"`` for a descriptive contrast.
        role: What the contrast does (``"decides"``, ``"reference"``,
            ``"descriptive"``).
        kind: One of :data:`KINDS`.
        arm_a: Store of arm A (the new or expert arm).
        mask_a: Mask of arm A (``"none"`` for arms without masks).
        arm_b: Store of the comparator.
        masks_b: Comparator masks; their per-fold C-indices are averaged.
    """

    name: str
    hypothesis: str
    role: str
    kind: str
    arm_a: str
    mask_a: str
    arm_b: str
    masks_b: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}.")
        if not self.masks_b:
            raise ValueError(f"Contrast {self.name!r} has no comparator mask.")
        if len(set(self.masks_b)) != len(self.masks_b):
            raise ValueError(f"Contrast {self.name!r} repeats a comparator mask.")


def _fold_rows(table: pd.DataFrame, mask_id: str) -> pd.DataFrame:
    """Rows of one mask indexed by (rep, outer_fold), one per fold."""
    rows = table[table["mask_id"] == mask_id]
    if rows.empty:
        raise ValueError(f"The fold table has no row for mask {mask_id!r}.")
    indexed = rows.set_index(list(FOLD_KEYS)).sort_index()
    if not indexed.index.is_unique:
        raise ValueError(f"Mask {mask_id!r} repeats a fold.")
    return indexed


def fold_differences(
    table_a: pd.DataFrame,
    mask_a: str,
    table_b: pd.DataFrame,
    masks_b: Sequence[str],
) -> pd.DataFrame:
    """Per-fold C-indices of A and of the comparator, and their difference.

    Args:
        table_a: Fold table of arm A (:func:`read_fold_table`).
        mask_a: Mask of arm A.
        table_b: Fold table of the comparator (may be the same table).
        masks_b: Comparator masks; C_j(B) is the mean of their ``c_harrell``.

    Returns:
        Indexed by (rep, outer_fold) in ascending order: ``c_a``, ``c_b``,
        ``d`` = c_a − c_b, ``n_train``, ``n_test``, ``n_masks_a`` (1) and
        ``n_masks_b``.

    Raises:
        ValueError: If a fold of A lacks a comparator mask, the two stores do
            not hold the same folds, or the fold sizes differ between them.
    """
    if not masks_b:
        raise ValueError("Need at least one comparator mask.")
    a = _fold_rows(table_a, mask_a)
    pieces = [_fold_rows(table_b, m) for m in masks_b]
    for mask, piece in zip(masks_b, pieces, strict=True):
        if not piece.index.equals(a.index):
            raise ValueError(
                f"Comparator mask {mask!r} does not hold exactly the folds of "
                f"{mask_a!r} ({len(piece)} vs {len(a)} folds)."
            )
        for column in ("n_train", "n_test"):
            if not np.array_equal(
                piece[column].to_numpy(dtype=np.int64),
                a[column].to_numpy(dtype=np.int64),
            ):
                raise ValueError(
                    f"Fold sizes ({column}) differ between {mask_a!r} and "
                    f"{mask!r}: the stores do not come from the same splits."
                )
    c_b = np.mean(
        np.vstack([p["c_harrell"].to_numpy(dtype=np.float64) for p in pieces]),
        axis=0,
    )
    c_a = a["c_harrell"].to_numpy(dtype=np.float64)
    if not (np.isfinite(c_a).all() and np.isfinite(c_b).all()):
        raise ValueError("A per-fold C-index is missing.")
    return pd.DataFrame(
        {
            "c_a": c_a,
            "c_b": c_b,
            "d": c_a - c_b,
            "n_train": a["n_train"].to_numpy(dtype=np.int64),
            "n_test": a["n_test"].to_numpy(dtype=np.int64),
            "n_masks_a": 1,
            "n_masks_b": len(masks_b),
        },
        index=a.index,
    )


def reverse_differences(diffs: pd.DataFrame) -> pd.DataFrame:
    """The same per-fold comparison oriented as B − A.

    :func:`fold_differences` averages the comparator side only, so a contrast
    whose many-mask side must come first (H2: mean over the 10 co-expression
    versions − expert) is computed as A − B with the masks on B and reversed
    here. Negation is exact in floating point, so every statistic of the
    reversed table is the exact negation (or swap) of the original's.

    Args:
        diffs: Output of :func:`fold_differences`.

    Returns:
        A copy with ``c_a`` and ``c_b`` swapped, ``d`` negated and
        ``n_masks_a``/``n_masks_b`` swapped; same index and sizes.
    """
    required = {"c_a", "c_b", "d", "n_masks_a", "n_masks_b"}
    missing = required - set(diffs.columns)
    if missing:
        raise ValueError(f"Not a fold_differences table: missing {sorted(missing)}.")
    out = diffs.copy()
    out["c_a"] = diffs["c_b"].to_numpy(dtype=np.float64)
    out["c_b"] = diffs["c_a"].to_numpy(dtype=np.float64)
    out["d"] = -diffs["d"].to_numpy(dtype=np.float64)
    out["n_masks_a"] = diffs["n_masks_b"].to_numpy()
    out["n_masks_b"] = diffs["n_masks_a"].to_numpy()
    return out


def contrast_statistics(
    diffs: pd.DataFrame,
    kind: str,
    *,
    margins: Sequence[float] = MARGINS,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Corrected resampled t and the decision rules of one contrast.

    Args:
        diffs: Output of :func:`fold_differences`.
        kind: One of :data:`KINDS`.
        margins: Margins to read the rules with (the first decides).
        alpha: Level of every test.

    Returns:
        A flat dict: ``n_folds``, ``n_train_mean``, ``n_test_mean``,
        ``c_fold_mean_a``/``_b``, ``rho_folds`` (Pearson correlation of the
        two arms' per-fold C), ``d_bar``, ``se``, ``df``, ``ci90_low``,
        ``ci90_high``, ``ci95_low``, ``ci95_high``, ``p_two_sided``; for
        ``"h1"`` also ``upper_bound_95``, ``superiority_p``, ``superior`` and,
        per margin m (key suffix ``_m003`` for 0.03), ``tost_p``,
        ``equivalent`` and ``h1_reading``; for ``"noninferiority"``,
        per margin, ``noninferiority_p`` and ``noninferior``.

    Raises:
        ValueError: For an unknown kind or no margin.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}.")
    if not margins:
        raise ValueError("Need at least one margin.")
    d = diffs["d"].to_numpy(dtype=np.float64)
    n_train = float(diffs["n_train"].mean())
    n_test = float(diffs["n_test"].mean())
    ct = corrected_resampled_t(d, n_train, n_test)
    c_a = diffs["c_a"].to_numpy(dtype=np.float64)
    c_b = diffs["c_b"].to_numpy(dtype=np.float64)
    rho = (
        float(np.corrcoef(c_a, c_b)[0, 1])
        if c_a.std() > 0 and c_b.std() > 0
        else np.nan
    )
    out: dict[str, Any] = {
        "n_folds": int(d.size),
        "n_train_mean": n_train,
        "n_test_mean": n_test,
        "c_fold_mean_a": float(c_a.mean()),
        "c_fold_mean_b": float(c_b.mean()),
        "rho_folds": rho,
        "d_bar": ct.estimate,
        "se": ct.se,
        "df": ct.df,
        "ci90_low": ct.ci90[0],
        "ci90_high": ct.ci90[1],
        "ci95_low": ct.ci95[0],
        "ci95_high": ct.ci95[1],
        "p_two_sided": ct.p_two_sided,
    }
    if kind == "h1":
        p_sup, superior = superiority(ct, alpha)
        out["upper_bound_95"] = upper_bound(ct, 0.95)
        out["superiority_p"] = p_sup
        out["superior"] = bool(superior)
        for m in margins:
            p_eq, equivalent = tost(ct, m, alpha)
            suffix = margin_suffix(m)
            out[f"tost_p{suffix}"] = p_eq
            out[f"equivalent{suffix}"] = bool(equivalent)
            out[f"h1_reading{suffix}"] = classify_h1(ct.ci90, ct.ci95, m)
    elif kind == "noninferiority":
        for m in margins:
            p_ni, noninferior = noninferiority(ct, m, alpha)
            suffix = margin_suffix(m)
            out[f"noninferiority_p{suffix}"] = p_ni
            out[f"noninferior{suffix}"] = bool(noninferior)
    return out


def margin_suffix(margin: float) -> str:
    """Column suffix of a margin: 0.03 → ``_m003``, 0.02 → ``_m002``."""
    hundredths = round(margin * 100)
    if not np.isclose(hundredths / 100, margin):
        raise ValueError(f"Margins must be whole hundredths, got {margin}.")
    return f"_m{hundredths:03d}"


def cw_by_rep(table: pd.DataFrame, mask_id: str) -> pd.Series:
    """C_w of one mask per repetition (Σ concordant / Σ comparable)."""
    rows = _fold_rows(table, mask_id).reset_index()
    sums = rows.groupby("rep")[["n_concordant", "n_comparable"]].sum()
    if (sums["n_comparable"] <= 0).any():
        raise ValueError(f"Mask {mask_id!r} has a repetition without comparable pairs.")
    cw = sums["n_concordant"] / sums["n_comparable"]
    return cw.astype(np.float64)


def cw_all(table: pd.DataFrame, mask_id: str) -> float:
    """C_w of one mask over every fold of the table."""
    rows = _fold_rows(table, mask_id)
    return float(rows["n_concordant"].sum()) / float(rows["n_comparable"].sum())


@dataclass(frozen=True)
class RandomizationResult:
    """Mask randomization test (ADR-0025).

    Attributes:
        reps: Repetitions whose C_w is averaged.
        stat_expert: The expert mask's statistic.
        stats_control: The control masks' statistics (in ``controls`` order).
        n_controls: R.
        n_at_or_above: Controls with a statistic ≥ the expert's.
        p: (1 + n_at_or_above) / (R + 1).
    """

    reps: tuple[int, ...]
    stat_expert: float
    stats_control: FloatArray
    n_controls: int
    n_at_or_above: int
    p: float

    def summary(self) -> dict[str, Any]:
        """Flat aggregates of the test."""
        controls = self.stats_control
        return {
            "rand_reps": "+".join(str(r) for r in self.reps),
            "rand_stat_expert": self.stat_expert,
            "rand_n_controls": self.n_controls,
            "rand_controls_mean": float(controls.mean()),
            "rand_controls_q025": float(np.quantile(controls, 0.025)),
            "rand_controls_q975": float(np.quantile(controls, 0.975)),
            "rand_n_at_or_above": self.n_at_or_above,
            "rand_p": self.p,
        }


def randomization_test(
    table: pd.DataFrame,
    expert: str,
    controls: Sequence[str],
    reps: Sequence[int],
) -> RandomizationResult:
    """Randomization test with C_w averaged over ``reps``.

    For each mask the statistic is the mean over ``reps`` of its C_w in each
    repetition (``pae_cox``: the five repetitions, R = 30; ``pc1_cox``:
    repetition 1 only, R = 999).

    Raises:
        ValueError: If a mask lacks one of the repetitions.
    """
    wanted = [int(r) for r in reps]
    if not wanted or not controls:
        raise ValueError("Need repetitions and control masks.")
    subset = table[table["rep"].isin(wanted)]

    def stat(mask_id: str) -> float:
        cw = cw_by_rep(subset, mask_id)
        if sorted(int(r) for r in cw.index) != sorted(wanted):
            raise ValueError(f"Mask {mask_id!r} lacks one of the repetitions {wanted}.")
        return float(cw.mean())

    expert_stat = stat(expert)
    control_stats = np.array([stat(m) for m in controls], dtype=np.float64)
    return RandomizationResult(
        reps=tuple(wanted),
        stat_expert=expert_stat,
        stats_control=control_stats,
        n_controls=int(control_stats.size),
        n_at_or_above=int(np.sum(control_stats >= expert_stat)),
        p=randomization_p(expert_stat, control_stats),
    )


def _risk_frame(predictions: pd.DataFrame, mask_id: str) -> pd.Series:
    """Stored risk (seed average) of one mask, indexed by (rep, outer, RID)."""
    rows = predictions[
        (predictions["mask_id"] == mask_id) & (predictions["seed"] == SEED_AVERAGE)
    ]
    if rows.empty:
        raise ValueError(f"No stored risk for mask {mask_id!r}.")
    series = rows.set_index([*FOLD_KEYS, "RID"])["risk"].sort_index()
    if not series.index.is_unique:
        raise ValueError(f"Mask {mask_id!r} repeats a prediction.")
    return series.astype(np.float64)


def bootstrap_contrast(
    predictions_a: pd.DataFrame,
    mask_a: str,
    predictions_b: pd.DataFrame,
    masks_b: Sequence[str],
    labels: pd.DataFrame,
    *,
    seed: int,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired, fold-stratified bootstrap of C_w(A) − mean_r C_w(B_r).

    Resamples patients within each (repetition, outer fold), as
    :func:`tfm.evaluation.statistical.paired_bootstrap_cw` does; a comparison
    only (ADR-0024).

    Args:
        predictions_a: Outer predictions of arm A (long format of the store).
        mask_a: Mask of arm A.
        predictions_b: Outer predictions of the comparator.
        masks_b: Comparator masks.
        labels: Index ``RID`` with ``time`` and ``event``.
        seed: Seed of the resampling (the config's global seed).
        n_boot: Replicates.

    Returns:
        ``boot_estimate``, ``boot_cw_a``, ``boot_cw_b``, ``boot_ci95_low``,
        ``boot_ci95_high``, ``boot_rho`` and ``boot_n``.

    Raises:
        ValueError: If the two arms did not predict exactly the same
            (repetition, fold, patient) rows.
    """
    risk_a = _risk_frame(predictions_a, mask_a)
    risks_b = []
    for mask in masks_b:
        risk = _risk_frame(predictions_b, mask)
        if not risk.index.equals(risk_a.index):
            raise ValueError(
                f"Mask {mask!r} was not predicted on exactly the rows of {mask_a!r}."
            )
        risks_b.append(risk.to_numpy())
    rids = risk_a.index.get_level_values("RID")
    missing = set(rids) - set(labels.index)
    if missing:
        raise ValueError(f"{len(missing)} predicted patients have no label.")
    lab = labels.loc[rids]
    reps = risk_a.index.get_level_values("rep").to_numpy(dtype=np.int64)
    outer = risk_a.index.get_level_values("outer_fold").to_numpy(dtype=np.int64)
    result = paired_bootstrap_cw(
        lab["time"].to_numpy(dtype=np.float64),
        lab["event"].to_numpy(dtype=bool),
        risk_a.to_numpy(),
        np.vstack(risks_b),
        reps * 1000 + outer,
        seed=seed,
        n_boot=n_boot,
    )
    return {
        "boot_estimate": result.estimate,
        "boot_cw_a": result.cw_a,
        "boot_cw_b": result.cw_b,
        "boot_ci95_low": result.ci[0],
        "boot_ci95_high": result.ci[1],
        "boot_rho": result.rho,
        "boot_n": result.n_boot,
    }


def reverse_bootstrap(boot: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`bootstrap_contrast`'s output oriented as B − A.

    The estimate is negated, the two arms' C_w are swapped and the percentile
    interval becomes (−high, −low): the percentile interval of the negated
    replicates. The correlation and the number of replicates do not change.
    """
    out = dict(boot)
    out["boot_estimate"] = -float(boot["boot_estimate"])
    out["boot_cw_a"] = float(boot["boot_cw_b"])
    out["boot_cw_b"] = float(boot["boot_cw_a"])
    out["boot_ci95_low"] = -float(boot["boot_ci95_high"])
    out["boot_ci95_high"] = -float(boot["boot_ci95_low"])
    return out


def arm_summary(table: pd.DataFrame, masks: Sequence[str]) -> dict[str, Any]:
    """C_w of an arm (one mask, or the mean of several) over every fold.

    With several masks (the control masks of H1) each value is the mean over
    masks of that mask's C_w; the per-repetition range is that of the mean.

    Returns:
        ``n_masks``, ``n_folds``, ``c_w``, ``c_w_rep_min``, ``c_w_rep_max``,
        ``c_fold_min``, ``c_fold_max`` (per-fold Harrell C, of the mean when
        several masks), ``uno_c``, ``auc_24``, ``auc_36`` (fold means, of the
        mask mean when several masks).
    """
    if not masks:
        raise ValueError("Need at least one mask.")
    per_mask = [_fold_rows(table, m) for m in masks]
    index = per_mask[0].index
    if any(not p.index.equals(index) for p in per_mask):
        raise ValueError("The masks do not hold the same folds.")
    cw = np.mean([cw_all(table, m) for m in masks])
    by_rep = pd.concat([cw_by_rep(table, m) for m in masks], axis=1).mean(axis=1)
    c_fold = np.mean(
        [p["c_harrell"].to_numpy(dtype=np.float64) for p in per_mask], axis=0
    )

    def fold_mean(column: str) -> float:
        values = np.mean(
            [p[column].to_numpy(dtype=np.float64) for p in per_mask], axis=0
        )
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if finite.size else float("nan")

    return {
        "n_masks": len(masks),
        "n_folds": int(len(index)),
        "c_w": float(cw),
        "c_w_rep_min": float(by_rep.min()),
        "c_w_rep_max": float(by_rep.max()),
        "c_fold_min": float(c_fold.min()),
        "c_fold_max": float(c_fold.max()),
        "uno_c": fold_mean("uno_c"),
        "auc_24": fold_mean("auc_24"),
        "auc_36": fold_mean("auc_36"),
    }


def store_identities(store: Any, arms: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The ``identity`` block of each store's metadata (``<arm>.meta.json``)."""
    out = {}
    for arm in arms:
        meta = json.loads(store.meta_path(arm).read_text(encoding="utf-8"))
        out[arm] = dict(meta["identity"])
    return out


def check_shared_identity(identities: Mapping[str, Mapping[str, Any]]) -> None:
    """Every store of the contrasts must share data and metric settings.

    Raises:
        RuntimeError: Naming the first key on which two stores differ.
    """
    arms = list(identities)
    first = identities[arms[0]]
    for arm in arms[1:]:
        for key in SHARED_IDENTITY:
            if identities[arm].get(key) != first.get(key):
                raise RuntimeError(
                    f"Stores {arms[0]!r} and {arm!r} differ in {key!r}: they "
                    "cannot be contrasted."
                )


def h4_summary(
    masks: pd.DataFrame,
    *,
    expert: str = "expert_tau1",
    n_permutations: int = 99,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """H4 as the stability analysis stored it, checked against its residuals.

    The p-value is not recomputed from the nodes: it is read from the expert
    row (``p_h4``) of ``stability_masks.csv`` and must equal
    (1 + #{permuted masks with T ≥ T(expert)}) / (R + 1) computed from the
    ``T`` column of the same table. Also
    returns the raw (unadjusted) stability of the expert mask against the
    permuted ones and the positive control, descriptive.

    Args:
        masks: ``reports/tables/stability_masks.csv`` (one row per mask, with
            ``mask_id``, ``kind`` (expert, perm, coexp), ``mean_S``,
            ``mean_kappa``, ``mean_h``, ``T`` and ``p_h4``).
        expert: The expert mask.
        n_permutations: R, the number of permuted masks expected (99).
        tol: Largest allowed difference between the stored and checked p.

    Returns:
        ``p``, ``t_expert``, ``t_perm_mean``, ``t_perm_sd``, ``n_permutations``,
        ``n_at_or_above``, the raw means of S, κ and h (expert, permuted
        mean), the permuted masks at or above the expert in mean S and in
        mean κ, ``n_coexp``, ``coexp_min_mean_s``, ``static_max_mean_s`` and
        ``positive_control``.

    Raises:
        ValueError: If a row is missing or duplicated, the number of permuted
            masks is not ``n_permutations``, a statistic is not finite, or the
            stored p differs from the one implied by the residuals.
    """
    rows = masks.set_index("mask_id")
    if not rows.index.is_unique:
        raise ValueError("stability_masks.csv repeats a mask.")
    if expert not in rows.index:
        raise ValueError(f"stability_masks.csv has no row for {expert!r}.")
    exp = rows.loc[expert]
    perm = rows[rows["kind"] == "perm"]
    coexp = rows[rows["kind"] == "coexp"]
    if len(perm) != n_permutations:
        raise ValueError(
            f"Expected {n_permutations} permuted masks, found {len(perm)}."
        )
    if coexp.empty:
        raise ValueError("stability_masks.csv has no co-expression mask.")
    t_perm = perm["T"].to_numpy(dtype=np.float64)
    t_exp = float(exp["T"])
    p_stored = float(exp["p_h4"])
    if not (np.isfinite(t_perm).all() and np.isfinite(t_exp) and np.isfinite(p_stored)):
        raise ValueError("A residual T or the stored p of H4 is not finite.")
    p_check = randomization_p(t_exp, t_perm)
    if abs(p_check - p_stored) > tol:
        raise ValueError(
            f"Stored p of H4 ({p_stored}) differs from the one its residuals imply "
            f"({p_check})."
        )
    s_perm = perm["mean_S"].to_numpy(dtype=np.float64)
    k_perm = perm["mean_kappa"].to_numpy(dtype=np.float64)
    static_s = np.append(s_perm, float(exp["mean_S"]))
    coexp_s = coexp["mean_S"].to_numpy(dtype=np.float64)
    return {
        "p": p_stored,
        "t_expert": t_exp,
        "t_perm_mean": float(t_perm.mean()),
        "t_perm_sd": float(t_perm.std(ddof=1)),
        "n_permutations": int(t_perm.size),
        "n_at_or_above": int(np.sum(t_perm >= t_exp)),
        "mean_s_expert": float(exp["mean_S"]),
        "mean_s_perm": float(s_perm.mean()),
        "n_perm_s_at_or_above": int(np.sum(s_perm >= float(exp["mean_S"]))),
        "mean_kappa_expert": float(exp["mean_kappa"]),
        "mean_kappa_perm": float(k_perm.mean()),
        "n_perm_kappa_at_or_above": int(np.sum(k_perm >= float(exp["mean_kappa"]))),
        "mean_h_expert": float(exp["mean_h"]),
        "mean_h_perm": float(perm["mean_h"].to_numpy(dtype=np.float64).mean()),
        "n_coexp": int(coexp_s.size),
        "coexp_min_mean_s": float(coexp_s.min()),
        "static_max_mean_s": float(static_s.max()),
        "positive_control": bool(coexp_s.min() > static_s.max()),
    }


def holm_family(
    pvalues: Mapping[str, float],
    rules: Mapping[str, str],
    *,
    alpha: float = ALPHA,
) -> dict[str, dict[str, Any]]:
    """Holm within one family and each hypothesis's rule on its adjusted p.

    Args:
        pvalues: Hypothesis → unadjusted p-value (H2's one-sided
            non-inferiority p, H4's randomization p, H5's p: two-sided if its
            d̄ > 0, else 1, and 1 if it was not run).
        rules: Hypothesis → ``"lt"`` (concluded when the adjusted p < α) or
            ``"le"`` (≤ α); see :data:`P_RULES`.
        alpha: Family-wise level.

    Returns:
        Hypothesis → ``{"p_raw", "p_holm", "rule", "concluded"}``, in the
        input order.

    Raises:
        ValueError: If the two mappings name different hypotheses or a rule is
            unknown.
    """
    if set(pvalues) != set(rules):
        raise ValueError("pvalues and rules must name the same hypotheses.")
    unknown = {r for r in rules.values() if r not in P_RULES}
    if unknown:
        raise ValueError(f"Unknown rule(s) {sorted(unknown)}; use one of {P_RULES}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    adjusted = holm(pvalues)
    out = {}
    for name in pvalues:
        p_adj = adjusted[name]
        rule = rules[name]
        concluded = p_adj < alpha if rule == "lt" else p_adj <= alpha
        out[name] = {
            "p_raw": float(pvalues[name]),
            "p_holm": p_adj,
            "rule": rule,
            "concluded": bool(concluded),
        }
    return out
