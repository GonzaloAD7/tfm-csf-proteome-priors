"""Secondary metrics and calibration (descriptive, preregistered).

Reads the prediction stores, per-fold tables and fit artifacts of every arm
and the cohort's labels, and computes, for every arm of the C_w table of the
primary contrasts (with the expert mask, and the mean over the permuted or
co-expression masks where an arm has masks), on each of the 25 outer folds
and with every IPCW weight from that fold's train patients:

* Uno's C truncated at τ = 1,461 days (risk score);
* the time-dependent AUC at 730 and 1,095 days, with the predicted
  probability of converting by t, 1 − Ŝ(t | x), and, next to it, with the
  risk score that the runner used for its fold tables;
* the Brier score at 730 and 1,095 days for every arm; the integrated Brier
  over the stored quarterly grid for the Cox arms and over each fold's four
  boundaries for the interval arms (ADR-0030: the Cox arms keep Ŝ only on
  the quarterly grid);
* the calibration at 1,095 days: slope and intercept in each fold, and
  deciles, slope and intercept with the five folds of each repetition
  together (each patient once; probabilities share an absolute scale);
* only as a bridge to the literature, the AUC of conversion within 1,095
  days (patients censored earlier excluded), next to the 0.758 of Cangas
  Caiza (preprint, another patient selection).

Each metric is summarized over the folds (mean and range); risks of different
folds are never pooled. Nothing has a decision rule. Before computing, every
store is checked (fold table = predictions, data fingerprint, metric settings,
the same test patients in every fold), and the recomputed Uno's C and
risk-based AUCs must equal the runner's fold tables. Outputs hold aggregates
only.

Usage::

    python scripts/08c_secondary_metrics.py
"""

from __future__ import annotations

import hashlib
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.contrasts import SHARED_IDENTITY, store_identities
from tfm.evaluation.secondary_metrics import (
    MetricSettings,
    admissible_horizons,
    calibration_by_rep,
    common_grid,
    fold_metrics,
    horizon_label,
    mean_over_masks,
    summarize_folds,
)
from tfm.training.nested_cv import (
    AUC_COLUMNS,
    G0NotPassedError,
    g0_gate,
    load_cohort_data,
    outer_fold_data,
    read_fold_table,
    read_predictions,
    runner_options_from_config,
    store_from_config,
    surv_column,
    verify_store,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: Display names of the arms in the thesis tables (as in the primary contrasts).
ARM_ES: dict[str, str] = {
    "clinical_light": "Clínico ligero",
    "clinical_full": "Clínico completo",
    "clinical_csf": "Clínico + LCR",
    "coxnet": "Cox con red elástica",
    "pca_cox": "PCA + Cox",
    "pc1_cox": "PC1 por pathway + Cox",
    "pae_cox": "Pathway-AE + Cox",
    "vae_cox": "VAE + Cox",
    "logit_interval": "Logística por intervalos",
    "hgb_interval": "HGB por intervalos",
    "tabpfn_interval": "TabPFN por intervalos",
}
#: Families of survival grid a store holds.
FAMILIES: tuple[str, ...] = ("cox", "interval")
#: Boundary columns of the interval arms' fit artifacts.
BOUNDARY_COLUMNS: tuple[str, ...] = ("t1_days", "t2_days", "t3_days", "t4_days")


@dataclass(frozen=True)
class ArmRow:
    """One row of the table: an arm and the masks averaged in it."""

    arm: str
    masks: tuple[str, ...]
    label: str
    family: str
    proteome: bool

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {self.family!r}.")
        if not self.masks or len(set(self.masks)) != len(self.masks):
            raise ValueError(f"Arm row {self.arm}/{self.label}: bad mask list.")


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _plain(node: Any) -> Any:
    return (
        OmegaConf.to_container(node, resolve=True)
        if OmegaConf.is_config(node)
        else node
    )


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with LF line endings (identical on every platform)."""
    ensure_dir(path.parent)
    path.write_bytes(text.encode("utf-8"))


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    frame.to_csv(path, index=False, lineterminator="\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_masks(
    value: Any, *, n_permutations: int, n_coexp: int
) -> tuple[tuple[str, ...], str]:
    """``(mask ids, label)`` of a mask entry of ``metrics.arms``.

    ``"permuted"`` → ``perm_s0001`` … ``perm_s{n}``; ``"coexp"`` →
    ``coexp_v01`` … ``coexp_v{n}``; a list → itself (its single element is
    the label).
    """
    if isinstance(value, str):
        if value == "permuted":
            if n_permutations < 1:
                raise ValueError("Need at least one permuted mask.")
            ids = tuple(f"perm_s{r:04d}" for r in range(1, n_permutations + 1))
            return ids, "permuted"
        if value == "coexp":
            if n_coexp < 1:
                raise ValueError("Need at least one co-expression version.")
            return tuple(f"coexp_v{v:02d}" for v in range(1, n_coexp + 1)), "coexp"
        raise ValueError(f"Unknown mask list {value!r}.")
    ids = tuple(str(v) for v in value)
    if len(ids) != 1:
        raise ValueError("A listed mask set must hold exactly one mask.")
    return ids, ids[0]


def arm_rows(block: DictConfig) -> list[ArmRow]:
    """The rows of ``metrics.arms``."""
    rows = []
    for item in _plain(block.arms):
        masks, label = resolve_masks(
            item["masks"],
            n_permutations=int(block.n_permutations),
            n_coexp=int(block.n_coexp_versions),
        )
        rows.append(
            ArmRow(
                arm=str(item["arm"]),
                masks=masks,
                label=label,
                family=str(item["family"]),
                proteome=bool(item["proteome"]),
            )
        )
    keys = [(r.arm, r.label) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Two arm rows share an arm and a mask set.")
    for arm in {r.arm for r in rows}:
        families = {(r.family, r.proteome) for r in rows if r.arm == arm}
        if len(families) != 1:
            raise ValueError(f"Arm {arm!r} has rows of different families.")
    return rows


def check_identities(
    identities: Mapping[str, Mapping[str, Any]],
    rows: Sequence[ArmRow],
    *,
    labels_fingerprint: str,
    proteome_fingerprint: str,
) -> list[str]:
    """Every store shares the metric settings and carries its data fingerprint.

    The stores of arms without proteome carry the fingerprint of the labels
    and covariates (recomputed now); the proteomic ones the configured one.

    Raises:
        RuntimeError: Naming the store and the key that differ.
    """
    settings = [k for k in SHARED_IDENTITY if k != "data_fingerprint"]
    arms = list(identities)
    first = identities[arms[0]]
    for arm in arms[1:]:
        for key in settings:
            if identities[arm].get(key) != first.get(key):
                raise RuntimeError(
                    f"Stores {arms[0]!r} and {arm!r} differ in {key!r}: their "
                    "metrics cannot be set side by side."
                )
    proteome_of = {r.arm: r.proteome for r in rows}
    lines = []
    for arm in arms:
        expected = proteome_fingerprint if proteome_of[arm] else labels_fingerprint
        found = str(identities[arm].get("data_fingerprint"))
        if found != expected:
            raise RuntimeError(
                f"Store {arm!r} carries data fingerprint {found[:8]}..., expected "
                f"{expected[:8]}...: it was written on other data."
            )
        kind = "proteome" if proteome_of[arm] else "labels"
        lines.append(f"  {arm:<16} data fingerprint {found[:8]} ({kind}): OK")
    return lines


def check_partitions(
    predictions: pd.DataFrame,
    test_rids: Mapping[tuple[int, int], tuple[int, ...]],
    masks: Sequence[str],
    arm: str,
) -> None:
    """Each mask holds exactly the test patients of every outer fold.

    Raises:
        RuntimeError: If a fold of a mask has other patients (counts only).
    """
    n_expected = sum(len(v) for v in test_rids.values())
    for mask in masks:
        rows = predictions[predictions["mask_id"] == mask]
        if len(rows) != n_expected:
            raise RuntimeError(
                f"Store {arm!r}, mask {mask!r}: {len(rows)} predictions, expected "
                f"{n_expected}."
            )
        by_fold = {
            (int(r), int(k)): set(g["RID"].astype(int))
            for (r, k), g in rows.groupby(["rep", "outer_fold"])
        }
        if set(by_fold) != set(test_rids):
            raise RuntimeError(
                f"Store {arm!r}, mask {mask!r}: holds {len(by_fold)} folds, "
                f"expected {len(test_rids)}."
            )
        for key, rids in test_rids.items():
            if by_fold[key] != set(rids):
                n_diff = len(by_fold[key] ^ set(rids))
                raise RuntimeError(
                    f"Store {arm!r}, mask {mask!r}, fold {key}: {n_diff} patients "
                    "differ from the split's test fold."
                )


def boundaries_by_fold(
    artifacts: Mapping[str, pd.DataFrame], folds: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], tuple[float, ...]]:
    """The four boundaries of every fold, equal in every interval arm.

    Raises:
        RuntimeError: If an arm lacks a fold or two arms disagree.
    """
    out: dict[tuple[int, int], tuple[float, ...]] = {}
    for arm, fit in artifacts.items():
        for key in folds:
            row = fit[(fit["rep"] == key[0]) & (fit["outer_fold"] == key[1])]
            if len(row) != 1:
                raise RuntimeError(f"{arm}__fit has {len(row)} rows for fold {key}.")
            values = tuple(float(row.iloc[0][c]) for c in BOUNDARY_COLUMNS)
            if not all(np.diff(values) > 0):
                raise RuntimeError(f"{arm}: boundaries of fold {key} not increasing.")
            if key in out and out[key] != values:
                raise RuntimeError(
                    f"Interval arms disagree on the boundaries of fold {key}."
                )
            out[key] = values
    return out


# -----------------------------------------------------------------------------
# Thesis tables (Spanish, decimal comma).
# -----------------------------------------------------------------------------


def _num(x: float, nd: int = 3, sign: bool = False) -> str:
    if not np.isfinite(x):
        return "---"
    text = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return f"${text.replace('.', '{,}')}$"


def _mask_es(row: Mapping[str, Any]) -> str:
    label = str(row["masks"])
    if label == "none":
        return "---"
    if label == "expert_tau1":
        return "experta"
    if label == "permuted":
        return f"{int(row['n_masks'])} permutadas"
    if label == "coexp":
        return f"{int(row['n_masks'])} coexpresión"
    return label


def _days_es(days: float) -> str:
    """``1095.0`` → ``"1.095"`` (Spanish thousands separator)."""
    return f"{int(days):,}".replace(",", ".")


def discrimination_tex(table: pd.DataFrame, settings: MetricSettings) -> str:
    """Uno's C, the time-dependent AUCs and the bridge AUC (fold means)."""
    h = [horizon_label(t) for t in settings.horizons]
    d = [_days_es(t) for t in settings.horizons]
    lines = [
        "% Generado por scripts/08c_secondary_metrics.py a partir de",
        "% reports/tables/secondary_metrics.csv. No editar a mano.",
        r"\begin{tabular}{l l c c c c}",
        r"\hline",
        rf"Brazo & Máscara & C de Uno & AUC {d[0]}\,d & AUC {d[1]}\,d & "
        r"AUC puente \\",
        r"\hline",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"{ARM_ES.get(str(row['arm']), str(row['arm']))} & {_mask_es(row)} & "
            f"{_num(float(row['uno_c_mean']))} & "
            f"{_num(float(row[f'auc_{h[0]}_mean']))} & "
            f"{_num(float(row[f'auc_{h[1]}_mean']))} & "
            f"{_num(float(row['bridge_auc_mean']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def brier_tex(table: pd.DataFrame, settings: MetricSettings) -> str:
    """Brier scores and calibration (fold means; calibration per repetition)."""
    h = [horizon_label(t) for t in settings.horizons]
    d = [_days_es(t) for t in settings.horizons]
    lines = [
        "% Generado por scripts/08c_secondary_metrics.py a partir de",
        "% reports/tables/secondary_metrics.csv. No editar a mano.",
        r"\begin{tabular}{l l c c c c c c}",
        r"\hline",
        # Two-line headers (\shortstack needs no package) keep it in the text
        # width.
        rf"Brazo & Máscara & \shortstack{{Brier\\{d[0]}\,d}} & "
        rf"\shortstack{{Brier\\{d[1]}\,d}} & \shortstack{{IBS\\rejilla}} & "
        r"\shortstack{IBS\\fronteras} & \shortstack{Pen-\\diente} & "
        r"\shortstack{Inter-\\cepto} \\",
        r"\hline",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"{ARM_ES.get(str(row['arm']), str(row['arm']))} & {_mask_es(row)} & "
            f"{_num(float(row[f'brier_{h[0]}_mean']))} & "
            f"{_num(float(row[f'brier_{h[1]}_mean']))} & "
            f"{_num(float(row['ibs_grid_mean']))} & "
            f"{_num(float(row['ibs_boundaries_mean']))} & "
            f"{_num(float(row['cal_slope_mean']), 2)} & "
            f"{_num(float(row['cal_intercept_mean']), 2, sign=True)} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def compact_tex(table: pd.DataFrame, settings: MetricSettings) -> str:
    """Uno's C, AUC, Brier and calibration at the calibration horizon.

    The thesis's results chapter shows this one table in place of
    :func:`discrimination_tex` and :func:`brier_tex`, which stay as outputs
    and keep their exact bytes. Here an intercept that rounds to zero prints
    without a sign, and the co-expression rows use the thesis's spelling.
    """
    h = horizon_label(settings.calibration_days)
    d = _days_es(settings.calibration_days)

    def intercept(x: float) -> str:
        if np.isfinite(x) and round(x, 2) == 0:
            return _num(0.0, 2)
        return _num(x, 2, sign=True)

    lines = [
        "% Generado por scripts/08c_secondary_metrics.py a partir de",
        "% reports/tables/secondary_metrics.csv. No editar a mano.",
        r"\begin{tabular}{l l c c c c c}",
        r"\hline",
        rf"Brazo & Máscara & C de Uno & \shortstack{{AUC\\{d}\,d}} & "
        rf"\shortstack{{Brier\\{d}\,d}} & Pendiente & Intercepto \\",
        r"\hline",
    ]
    for _, row in table.iterrows():
        mask = _mask_es(row).replace("coexpresión", "co-expresión")
        lines.append(
            f"{ARM_ES.get(str(row['arm']), str(row['arm']))} & {mask} & "
            f"{_num(float(row['uno_c_mean']))} & "
            f"{_num(float(row[f'auc_{h}_mean']))} & "
            f"{_num(float(row[f'brier_{h}_mean']))} & "
            f"{_num(float(row['cal_slope_mean']), 2)} & "
            f"{intercept(float(row['cal_intercept_mean']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# The run.
# -----------------------------------------------------------------------------


def _nan_counts(
    folds_table: pd.DataFrame, rows: Sequence[ArmRow], columns: Sequence[str]
) -> dict[str, int]:
    """NaN fold values of each metric among the arm rows it applies to."""
    family = {(r.arm, r.label): r.family for r in rows}
    fam = pd.Series(
        [
            family[(a, m)]
            for a, m in zip(folds_table["arm"], folds_table["masks"], strict=True)
        ],
        index=folds_table.index,
    )
    only = {"ibs_grid": "cox", "ibs_boundaries": "interval"}
    out = {}
    for column in columns:
        values = folds_table[column]
        if column in only:
            values = values[fam == only[column]]
        out[column] = int(values.isna().sum())
    return out


def _censored_counts(folds_table: pd.DataFrame) -> tuple[int, int]:
    """Folds and test patients censored at the last train time (one arm row)."""
    first = folds_table[
        (folds_table["arm"] == folds_table["arm"].iloc[0])
        & (folds_table["masks"] == folds_table["masks"].iloc[0])
    ]
    counts = first["brier_censored"].to_numpy(dtype=np.float64)
    return int((counts > 0).sum()), int(counts.sum())


def settings_from_block(block: DictConfig) -> MetricSettings:
    """The horizons of ``metrics``."""
    return MetricSettings(
        uno_tau_days=float(block.uno_tau_days),
        horizons=tuple(float(t) for t in block.horizons_days),
        calibration_days=float(block.calibration_days),
        bridge_days=float(block.bridge_days),
        n_bins=int(block.calibration_bins),
    )


def run_secondary_metrics(
    cfg: DictConfig, *, base_yaml: Path | None = None
) -> dict[str, Any]:
    """Compute and write the secondary metrics.

    Args:
        cfg: The composed config (``configs/experiment/metrics.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only).

    Returns:
        ``{"table", "folds", "calibration", "calibration_reps"}`` frames and
        the ``grid``.

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    gate = g0_gate(cfg, base_yaml=base_yaml)
    if not gate.open:
        raise G0NotPassedError(
            "The secondary metrics read proteomic outcome results: Gate G0 must be "
            "open (ADR-0017, ADR-0028)."
        )
    started = time.perf_counter()
    block = cfg.metrics
    reps = [int(r) for r in block.reps]
    settings = settings_from_block(block)
    columns = settings.metric_columns()
    tol = float(block.check_tol)
    rows = arm_rows(block)
    arms = sorted({r.arm for r in rows})
    store = store_from_config(cfg)
    outputs = block.outputs

    data = load_cohort_data(cfg, with_proteomics=False, base_yaml=base_yaml)
    labels = data.labels
    splits = load_repeated_splits(cfg)
    options = runner_options_from_config(cfg)

    # Store checks.
    check_lines = check_identities(
        store_identities(store, arms),
        rows,
        labels_fingerprint=data.fingerprint,
        proteome_fingerprint=str(block.proteome_fingerprint),
    )
    for arm in arms:
        verified = verify_store(store, arm, labels)
        check_lines.append(
            f"  {arm:<16} masks {int(verified['mask_id'].nunique()):>4}  fold table "
            "= predictions (C_w per mask and repetition): OK"
        )

    # Folds: the train patients give Ĝ; the test patients are scored.
    folds: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, tuple[int, ...]]] = {}
    for rep in reps:
        for k in range(len(splits[rep])):
            train, test = outer_fold_data(data, splits, rep, k, options)
            folds[(rep, k)] = (train.y, test.y, tuple(int(r) for r in test.rids))
    fold_keys = sorted(folds)
    test_rids = {key: value[2] for key, value in folds.items()}

    candidates = [float(t) for t in block.grid_candidates_days]
    grid = common_grid(candidates, [(v[0], v[1]) for v in folds.values()])
    first_admissible = pd.Series(
        [admissible_horizons(candidates, v[0], v[1])[0] for v in folds.values()]
    ).value_counts()
    interval_arms = sorted({r.arm for r in rows if r.family == "interval"})
    artifacts = {
        arm: pd.read_parquet(store.artifact_path(arm, "fit")) for arm in interval_arms
    }
    boundaries = boundaries_by_fold(artifacts, fold_keys) if artifacts else {}
    n_boundaries_admissible = sum(
        len(admissible_horizons(b, folds[key][0], folds[key][1])) == len(b)
        for key, b in boundaries.items()
    )
    if boundaries and n_boundaries_admissible != len(boundaries):
        raise RuntimeError(
            f"Only {n_boundaries_admissible} of {len(boundaries)} folds can weight "
            "all four boundaries: the boundary grid would need truncating."
        )

    # Fold metrics.
    fold_tables = {}
    for arm in arms:
        table = read_fold_table(store, arm)
        fold_tables[arm] = table[table["rep"].isin(reps)]
    all_rows = []
    max_gap = {"uno_c": 0.0, **{c: 0.0 for c in AUC_COLUMNS}}
    auc_days = {c: float(cfg.nested_cv.auc_days[c]) for c in AUC_COLUMNS}
    stored_predictions = {}
    for arm in arms:
        pred = read_predictions(store, arm)
        stored_predictions[arm] = pred[(pred["seed"] == -1) & pred["rep"].isin(reps)]
    for row in rows:
        pred = stored_predictions[row.arm]
        pred = pred[pred["mask_id"].isin(row.masks)]
        check_partitions(pred, test_rids, row.masks, row.arm)
        table = fold_tables[row.arm]
        per_mask = []
        for mask in row.masks:
            by_fold = pred[pred["mask_id"] == mask]
            for key in fold_keys:
                y_train, y_test, rids = folds[key]
                g = by_fold[
                    (by_fold["rep"] == key[0]) & (by_fold["outer_fold"] == key[1])
                ].set_index("RID")
                g = g.loc[list(rids)]
                values = fold_metrics(
                    y_train,
                    y_test,
                    g["risk"].to_numpy(dtype=np.float64),
                    g,
                    settings,
                    grid=grid if row.family == "cox" else None,
                    boundaries=boundaries[key] if row.family == "interval" else None,
                )
                stored = table[
                    (table["rep"] == key[0])
                    & (table["outer_fold"] == key[1])
                    & (table["mask_id"] == mask)
                ]
                if len(stored) != 1:
                    raise RuntimeError(f"{row.arm}/{mask}: fold {key} not in table.")
                pairs = [("uno_c", "uno_c")] + [
                    (c, f"auc_{horizon_label(auc_days[c])}_risk") for c in AUC_COLUMNS
                ]
                for stored_col, mine in pairs:
                    a, b = float(stored.iloc[0][stored_col]), values[mine]
                    if np.isnan(a) and np.isnan(b):
                        continue
                    gap = abs(a - b)
                    if not gap <= tol:
                        raise RuntimeError(
                            f"{row.arm}/{mask}, fold {key}: {stored_col} of the fold "
                            f"table ({a!r}) != recomputed ({b!r})."
                        )
                    max_gap[stored_col] = max(max_gap[stored_col], gap)
                per_mask.append(
                    {"rep": key[0], "outer_fold": key[1], "mask_id": mask, **values}
                )
        frame = pd.DataFrame(per_mask)
        extra = ["bridge_n", "bridge_cases", "brier_censored"]
        means = mean_over_masks(frame, [*columns, *extra])
        means.insert(0, "masks", row.label)
        means.insert(0, "arm", row.arm)
        all_rows.append(means)
    folds_table = pd.concat(all_rows, ignore_index=True)

    # Calibration with the folds of each repetition together.
    cal_column = surv_column(settings.calibration_days)
    groups_frames, rep_frames = [], []
    for row in rows:
        pred = stored_predictions[row.arm]
        pred = pred[pred["mask_id"].isin(row.masks)]
        summaries = []
        for mask in row.masks:
            rows_mask = pred[pred["mask_id"] == mask][["rep", "RID", cal_column]]
            groups, summary = calibration_by_rep(
                rows_mask, labels, settings.calibration_days, settings.n_bins
            )
            summaries.append(summary)
            if len(row.masks) == 1:
                groups.insert(0, "masks", row.label)
                groups.insert(0, "arm", row.arm)
                groups_frames.append(groups)
        stacked = pd.concat(summaries, ignore_index=True)
        mean_rep = stacked.groupby("rep", sort=True).mean(numeric_only=True)
        mean_rep = mean_rep.reset_index()
        mean_rep.insert(1, "n_masks", len(row.masks))
        mean_rep.insert(0, "masks", row.label)
        mean_rep.insert(0, "arm", row.arm)
        rep_frames.append(mean_rep)
    calibration = pd.concat(groups_frames, ignore_index=True)
    calibration_reps = pd.concat(rep_frames, ignore_index=True)

    # Summary table.
    summary_rows = []
    for row in rows:
        f = folds_table[
            (folds_table["arm"] == row.arm) & (folds_table["masks"] == row.label)
        ]
        c = calibration_reps[
            (calibration_reps["arm"] == row.arm)
            & (calibration_reps["masks"] == row.label)
        ]
        out: dict[str, Any] = {
            "arm": row.arm,
            "masks": row.label,
            "n_masks": len(row.masks),
            "family": row.family,
            "n_folds": int(len(f)),
        }
        out.update(summarize_folds(f, columns))
        out["bridge_n_mean"] = float(f["bridge_n"].mean())
        out["bridge_cases_mean"] = float(f["bridge_cases"].mean())
        for t in settings.horizons:
            h = horizon_label(t)
            diff = (f[f"auc_{h}"] - f[f"auc_{h}_risk"]).abs()
            out[f"auc_{h}_max_abs_diff_risk"] = float(diff.max())
        for key in ("slope", "intercept"):
            out[f"cal_{key}_mean"] = float(c[key].mean())
            out[f"cal_{key}_min"] = float(c[key].min())
            out[f"cal_{key}_max"] = float(c[key].max())
        out["cal_pred_risk_mean"] = float(c["pred_risk_mean"].mean())
        out["cal_obs_risk_km"] = float(c["obs_risk_km"].mean())
        summary_rows.append(out)
    table_out = pd.DataFrame(summary_rows)

    # Outputs.
    paths = {k: Path(str(v)) for k, v in _plain(outputs).items()}
    _write_csv(table_out, paths["table"])
    _write_csv(folds_table, paths["folds"])
    _write_csv(calibration, paths["calibration"])
    _write_csv(calibration_reps, paths["calibration_reps"])
    _write_text(paths["tex"], discrimination_tex(table_out, settings))
    _write_text(paths["tex_brier"], brier_tex(table_out, settings))
    _write_text(paths["tex_compact"], compact_tex(table_out, settings))
    seconds = time.perf_counter() - started
    lines = log_lines(
        cfg,
        settings,
        table_out,
        calibration_reps,
        check_lines,
        grid=grid,
        first_admissible=first_admissible,
        n_folds=len(fold_keys),
        n_boundaries_admissible=n_boundaries_admissible if boundaries else 0,
        boundaries=boundaries,
        max_gap=max_gap,
        nan_counts=_nan_counts(folds_table, rows, columns),
        brier_censored=_censored_counts(folds_table),
        outputs=[p for k, p in paths.items() if k != "log"],
        seconds=seconds,
    )
    _write_text(paths["log"], "\n".join(lines) + "\n")
    logger.info("Secondary metrics written (%d arm rows, %.1f s).", len(rows), seconds)
    return {
        "table": table_out,
        "folds": folds_table,
        "calibration": calibration,
        "calibration_reps": calibration_reps,
        "grid": grid,
    }


def log_lines(
    cfg: DictConfig,
    settings: MetricSettings,
    table: pd.DataFrame,
    calibration_reps: pd.DataFrame,
    check_lines: Sequence[str],
    *,
    grid: Sequence[float],
    first_admissible: pd.Series,
    n_folds: int,
    n_boundaries_admissible: int,
    boundaries: Mapping[tuple[int, int], tuple[float, ...]],
    max_gap: Mapping[str, float],
    nan_counts: Mapping[str, int],
    brier_censored: tuple[int, int],
    outputs: Sequence[Path],
    seconds: float,
) -> list[str]:
    """The run's log (aggregates only)."""
    block = cfg.metrics
    h = [horizon_label(t) for t in settings.horizons]
    lines = [
        "Secondary metrics and calibration (descriptive)",
        f"Date       : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git HEAD   : {_git_sha()}",
        f"Repetitions: {list(block.reps)} ({n_folds} outer folds); Uno tau "
        f"{settings.uno_tau_days:g} d; horizons "
        f"{[float(t) for t in settings.horizons]}; "
        f"calibration {settings.calibration_days:g} d ({settings.n_bins} groups); "
        f"bridge {settings.bridge_days:g} d",
        f"Run time   : {seconds:.1f} s",
        "",
        "Store checks:",
        *check_lines,
        "",
        "Recomputed vs the runner's fold tables (max |difference|):",
    ]
    lines += [f"  {k:<8} {v:.2e}" for k, v in max_gap.items()]
    lines += [
        "",
        "Integrated Brier grids:",
        f"  Cox arms: stored quarterly horizons admissible in every fold: "
        f"{len(grid)} points, {grid[0]:g}-{grid[-1]:g} days "
        "(inside [min, max) of each fold's test times and below its largest "
        "train time).",
        "  First admissible quarterly horizon per fold: "
        + ", ".join(
            f"{float(k):g} d in {int(v)}"
            for k, v in first_admissible.sort_index().items()
        ),
    ]
    if boundaries:
        b = np.array(list(boundaries.values()))
        lines.append(
            f"  Interval arms: each fold's four boundaries, admissible in "
            f"{n_boundaries_admissible} of {len(boundaries)} folds; equal in the "
            "three interval arms."
        )
        for j, column in enumerate(BOUNDARY_COLUMNS):
            lines.append(
                f"    {column}: median {np.median(b[:, j]):g}, range "
                f"{b[:, j].min():g}-{b[:, j].max():g}"
            )
        lines.append(
            f"    t4 above {grid[-1]:g} d (the last Cox horizon) in "
            f"{int((b[:, 3] > grid[-1]).sum())} of {len(b)} folds."
        )
    lines += [
        "",
        f"Brier scores: in {brier_censored[0]} of {n_folds} folds, "
        f"{brier_censored[1]} test patient(s) in all were followed beyond the "
        "fold's last train time and are censored there (censor_beyond); every "
        "Brier score at a horizon below that time is unchanged by it.",
    ]
    lines += [
        "",
        "Metrics not estimable (NaN fold values over the arm rows each metric "
        "applies to; ibs_grid is for the Cox arms, ibs_boundaries for the "
        "interval arms):",
    ]
    lines += [f"  {k:<20} {v}" for k, v in nan_counts.items()]
    lines += [
        "",
        "Per arm (mean, median over folds [min, max]; for mask sets, the "
        "per-fold mean over masks):",
    ]
    for _, row in table.iterrows():
        name = f"{row['arm']} / {row['masks']} ({int(row['n_masks'])})"
        lines.append(f"  {name}")
        for metric in (
            "uno_c",
            f"auc_{h[0]}",
            f"auc_{h[1]}",
            f"auc_{h[0]}_risk",
            f"auc_{h[1]}_risk",
            f"brier_{h[0]}",
            f"brier_{h[1]}",
            "ibs_grid",
            "ibs_boundaries",
            "bridge_auc",
            "cal_slope_fold",
            "cal_intercept_fold",
        ):
            n = int(row[f"{metric}_n"])
            if n == 0:
                continue
            lines.append(
                f"    {metric:<20} {row[f'{metric}_mean']:.4f}, "
                f"{row[f'{metric}_median']:.4f} "
                f"[{row[f'{metric}_min']:.4f}, {row[f'{metric}_max']:.4f}] (n {n})"
            )
        lines.append(
            f"    AUC with 1-S(t) vs risk, max |diff| over folds: "
            f"{h[0]} d {row[f'auc_{h[0]}_max_abs_diff_risk']:.4f}, "
            f"{h[1]} d {row[f'auc_{h[1]}_max_abs_diff_risk']:.4f}"
        )
        lines.append(
            f"    bridge: mean {row['bridge_n_mean']:.1f} patients and "
            f"{row['bridge_cases_mean']:.1f} cases per fold"
        )
        lines.append(
            f"    calibration at {settings.calibration_days:g} d, folds of each "
            f"repetition together: slope {row['cal_slope_mean']:.3f} "
            f"[{row['cal_slope_min']:.3f}, {row['cal_slope_max']:.3f}], intercept "
            f"{row['cal_intercept_mean']:+.3f} [{row['cal_intercept_min']:+.3f}, "
            f"{row['cal_intercept_max']:+.3f}], mean predicted risk "
            f"{row['cal_pred_risk_mean']:.3f} vs Kaplan-Meier "
            f"{row['cal_obs_risk_km']:.3f}"
        )
    lines += [
        "",
        f"Bridge AUC reference: {float(block.bridge_reference_auc):.3f} (Cangas "
        "Caiza, CSF SomaScan, preprint, other selection; orientation only).",
        "",
        "Output files (sha256):",
    ]
    lines += [f"  {p.name:<40} {_sha256(p)}" for p in outputs]
    return lines


@hydra.main(
    config_path="../configs", config_name="experiment/metrics", version_base=None
)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_secondary_metrics(cfg)


if __name__ == "__main__":
    main()
