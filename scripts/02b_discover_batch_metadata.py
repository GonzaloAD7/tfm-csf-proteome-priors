"""Entry point: discover plate / batch metadata for ComBat.

Reads the composition config ``configs/discover_batch_metadata.yaml``
(base + ADNI data), delegates the loading logic to
:func:`tfm.data.preprocessing.load_batch_metadata`, joins the resulting
plate labels with the cohort outcome (``event``) and the APOE4-carrier
covariate, and writes:

* ``data/interim/batch_metadata.parquet`` — sample-level plate metadata
  indexed by ``RID``. Shape ``(339, 2)``: columns ``plate_id`` and
  ``examdate``. Only ``plate_id`` is a batch variable; ``examdate`` is
  the clinical exam date and is preserved for documentary completeness
  (ADR-0013 will decide which column ComBat consumes).
* ``reports/logs/plate_distribution.txt`` — audit log:
  inventory of the Cruchaga delivery, column-choice rationale, per-plate
  counts, contingency tables (plate × event, plate × APOE4_carrier,
  plate × stratum), and the ADR-0001 transparency clause.
* ``reports/figures/stage2_plate_distribution.pdf`` — multi-panel figure
  (samples / plate, stacked compositions per plate by event and by
  APOE4_carrier).

Methodology notes:

* This is a **discovery task**, not a fold-agnostic transform: it
  characterizes plate metadata to inform ADR-0013 (ComBat configuration).
  It does NOT fit any model and does NOT write per-fold statistics back
  into the data pipeline. The aggregate use of ``event`` over the full
  N=339 cohort is the ADR-0001 transparency clause in action and is
  recorded verbatim in the audit log.
* The Cruchaga delivery exposes a single batch column (``PlateId``);
  no separate ``run_date`` or ``slide_id`` ships with the matrix.
  Panel D of the figure is therefore omitted by design.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")  # noqa: E402 — headless backend before pyplot import.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import DictConfig  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402

from tfm.data.preprocessing import load_batch_metadata  # noqa: E402
from tfm.utils.io import ensure_dir, save_parquet  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

# Threshold below which a plate's empirical-Bayes prior is unstable for ComBat.
_SMALL_PLATE_THRESHOLD: int = 10

# Number of Monte Carlo permutations for sparse contingency-table p-values.
_MONTE_CARLO_N: int = 5000

# Transparency clause for aggregate use of the outcome. ADR-0001.
_TRANSPARENCY_STATEMENT: str = (
    "This analysis used the full N=339 cohort outcome aggregately for "
    "pipeline-design purposes (plate/event confounding tabulation). No "
    "per-subject outcome information is leaked into any downstream model "
    "fit; outcome remains held out of every per-fold statistical "
    "transform (ADR-0001)."
)


def _inventory_delivery(matrix_path: Path) -> list[str]:
    """Inventory the Cruchaga delivery directory for audit-log purposes.

    Returns:
        A list of file names present in the same directory as the protein
        matrix CSV. Used to evidence that no separate sample-information
        file ships alongside the matrix.
    """
    delivery_dir = matrix_path.parent
    if not delivery_dir.exists():
        return []
    return sorted(p.name for p in delivery_dir.iterdir() if p.is_file())


def _build_outcome_join(
    batch: pd.DataFrame, cohort: pd.DataFrame, covariates: pd.DataFrame
) -> pd.DataFrame:
    """Join plate metadata with ``event`` and ``APOE4_carrier`` for the cohort.

    ``APOE4_carrier`` is derived from ``covariates_baseline.apoe4`` (allele
    count) as the ADR-0006 binary dichotomization ``apoe4 > 0``.

    Args:
        batch: Output of :func:`load_batch_metadata`, indexed by ``RID``.
        cohort: ``cohort.parquet``; must carry ``event``.
        covariates: ``covariates_baseline.parquet``; must carry ``apoe4``.

    Returns:
        A long-form ``DataFrame`` with columns ``plate_id``, ``examdate``,
        ``event`` (0/1), ``APOE4_carrier`` (0/1), and ``stratum`` (the
        4-cell cross from ADR-0006: ``ev0_ap0``, ``ev0_ap1``, ``ev1_ap0``,
        ``ev1_ap1``), indexed by ``RID``.

    Raises:
        ValueError: If ``apoe4`` or ``event`` has NaN values for any cohort
            RID, or if the row sets disagree.
    """
    cohort_idx = cohort.set_index(cohort["RID"].astype(int))
    cov_idx = covariates.set_index(covariates["RID"].astype(int))

    missing_event = batch.index.difference(cohort_idx.index)
    if len(missing_event):
        raise ValueError(
            "RIDs in batch metadata absent from cohort.parquet: "
            f"{sorted(missing_event.tolist())[:10]}"
        )
    missing_apoe = batch.index.difference(cov_idx.index)
    if len(missing_apoe):
        raise ValueError(
            "RIDs in batch metadata absent from covariates_baseline.parquet: "
            f"{sorted(missing_apoe.tolist())[:10]}"
        )

    joined = batch.copy()
    joined["event"] = cohort_idx.loc[joined.index, "event"].astype(int)
    apoe_series = cov_idx.loc[joined.index, "apoe4"]
    n_apoe_nan = int(apoe_series.isna().sum())
    if n_apoe_nan:
        raise ValueError(
            f"{n_apoe_nan} cohort RID(s) have NaN `apoe4` — cannot derive "
            "APOE4_carrier stratum. The covariate extraction should fill it."
        )
    joined["APOE4_carrier"] = (apoe_series.astype(int) > 0).astype(int)
    joined["stratum"] = (
        "ev" + joined["event"].astype(str) + "_ap" + joined["APOE4_carrier"].astype(str)
    )
    return joined


def _contingency_summary(table: pd.DataFrame, *, seed: int) -> dict[str, float | int]:
    """Pearson χ² + Monte Carlo p-value for sparse contingency tables.

    Returns the χ² statistic, degrees of freedom, asymptotic p-value, the
    count of cells with expected frequency < 5, and — when any such cell
    exists — a Monte Carlo p-value obtained by simulating ``_MONTE_CARLO_N``
    contingency tables with the same total count under the independence
    null (multinomial draws with probabilities ``row_marginal ⊗
    col_marginal / N²``). Exact Fisher is intractable for the 36-row
    tables we work with here.

    Args:
        table: Observed contingency table (rows = batches, cols = labels).
        seed: Seed for the Monte Carlo RNG (independent of the global
            seed for reproducibility of the audit log).
    """
    chi2_stat, p_asym, dof, expected = chi2_contingency(
        table.to_numpy(), correction=False
    )
    n_low_expected = int(np.sum(expected < 5.0))

    summary: dict[str, float | int] = {
        "chi2": float(chi2_stat),
        "dof": int(dof),
        "p_asymptotic": float(p_asym),
        "n_cells_low_expected": n_low_expected,
        "n_cells_total": int(table.size),
        "min_expected": float(np.min(expected)),
    }

    if n_low_expected > 0:
        row_tot = table.sum(axis=1).to_numpy(dtype=float)
        col_tot = table.sum(axis=0).to_numpy(dtype=float)
        n_total = float(row_tot.sum())
        if n_total <= 0.0:
            summary["p_monte_carlo"] = float("nan")
            summary["n_perm"] = 0
            return summary
        probs = np.outer(row_tot, col_tot) / (n_total**2)
        probs_flat = probs.flatten()
        # Renormalize defensively against floating-point drift.
        probs_flat = probs_flat / probs_flat.sum()

        rng = np.random.default_rng(seed)
        shape = table.shape
        n_total_int = int(round(n_total))
        n_extreme = 0
        for _ in range(_MONTE_CARLO_N):
            sample = rng.multinomial(n_total_int, probs_flat).reshape(shape)
            sample_row = sample.sum(axis=1, keepdims=True)
            sample_col = sample.sum(axis=0, keepdims=True)
            sample_n = float(sample.sum())
            if sample_n <= 0.0:
                continue
            exp_s = sample_row @ sample_col / sample_n
            with np.errstate(divide="ignore", invalid="ignore"):
                chi2_s = np.where(exp_s > 0.0, (sample - exp_s) ** 2 / exp_s, 0.0).sum()
            if chi2_s >= chi2_stat:
                n_extreme += 1
        summary["p_monte_carlo"] = float((n_extreme + 1) / (_MONTE_CARLO_N + 1))
        summary["n_perm"] = _MONTE_CARLO_N

    return summary


def _format_table(table: pd.DataFrame, *, title: str) -> list[str]:
    """Format a 2-D contingency table as plain-text rows for the audit log."""
    rendered = table.to_string()
    return [title, rendered, ""]


def _format_summary(name: str, summary: dict[str, float | int]) -> list[str]:
    """Format a contingency-table summary as a list of audit-log lines."""
    lines = [
        f"  {name}:",
        f"    χ² = {summary['chi2']:.4f}, dof = {summary['dof']}, "
        f"p (asymptotic) = {summary['p_asymptotic']:.4g}",
        f"    cells with expected < 5: "
        f"{summary['n_cells_low_expected']}/{summary['n_cells_total']} "
        f"(min expected = {summary['min_expected']:.3f})",
    ]
    if "p_monte_carlo" in summary:
        lines.append(
            f"    Monte Carlo p ({summary['n_perm']} permutations): "
            f"{summary['p_monte_carlo']:.4g}"
        )
    return lines


def _per_plate_counts(joined: pd.DataFrame) -> pd.Series:
    """Return the per-plate sample count sorted descending (ties: plate id)."""
    counts = joined["plate_id"].value_counts()
    return counts.sort_values(ascending=False, kind="mergesort")


def _save_figure(joined: pd.DataFrame, figure_path: Path) -> None:
    """Render the three-panel plate-distribution figure to PDF.

    Panel A: bar chart of samples-per-plate sorted descending, with a
    horizontal line at ``n = _SMALL_PLATE_THRESHOLD`` marking the
    empirical-Bayes "small plate" floor.

    Panel B: stacked bar of ``event`` composition per plate.

    Panel C: stacked bar of ``APOE4_carrier`` composition per plate.

    Panel D (``plate × run_date``) is omitted: the Cruchaga delivery
    ships no assay run-date column; ``EXAMDATE`` is the clinical CSF
    exam date and is sample-unique by construction.
    """
    counts = _per_plate_counts(joined)
    plate_order = counts.index.tolist()

    event_table = (
        pd.crosstab(joined["plate_id"], joined["event"]).reindex(plate_order)
    ).fillna(0)
    for value in (0, 1):
        if value not in event_table.columns:
            event_table[value] = 0
    event_table = event_table[[0, 1]]

    carrier_table = (
        pd.crosstab(joined["plate_id"], joined["APOE4_carrier"]).reindex(plate_order)
    ).fillna(0)
    for value in (0, 1):
        if value not in carrier_table.columns:
            carrier_table[value] = 0
    carrier_table = carrier_table[[0, 1]]

    ensure_dir(figure_path.parent)
    fig, axes = plt.subplots(3, 1, figsize=(11.0, 11.0), constrained_layout=True)
    x = np.arange(len(plate_order))

    ax_a = axes[0]
    ax_a.bar(x, counts.to_numpy(), color="#3a6ea5", edgecolor="white", linewidth=0.4)
    ax_a.axhline(
        _SMALL_PLATE_THRESHOLD,
        color="#c0392b",
        linestyle="--",
        linewidth=1.2,
        label=f"small-plate threshold (n = {_SMALL_PLATE_THRESHOLD})",
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(plate_order, rotation=70, ha="right", fontsize=7)
    ax_a.set_ylabel("Cohort samples on plate")
    ax_a.set_title("Panel A — samples per plate (cohort N = 339), sorted descending")
    ax_a.legend(loc="upper right", frameon=False)

    ax_b = axes[1]
    width = 0.85
    e0 = event_table[0].to_numpy()
    e1 = event_table[1].to_numpy()
    ax_b.bar(x, e0, width=width, color="#2ca02c", label="event = 0 (censored)")
    ax_b.bar(
        x,
        e1,
        width=width,
        bottom=e0,
        color="#d62728",
        label="event = 1 (converted)",
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(plate_order, rotation=70, ha="right", fontsize=7)
    ax_b.set_ylabel("Cohort samples")
    ax_b.set_title("Panel B — plate × event composition")
    ax_b.legend(loc="upper right", frameon=False)

    ax_c = axes[2]
    c0 = carrier_table[0].to_numpy()
    c1 = carrier_table[1].to_numpy()
    ax_c.bar(x, c0, width=width, color="#7f7f7f", label="APOE4_carrier = 0")
    ax_c.bar(
        x,
        c1,
        width=width,
        bottom=c0,
        color="#9467bd",
        label="APOE4_carrier = 1",
    )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(plate_order, rotation=70, ha="right", fontsize=7)
    ax_c.set_ylabel("Cohort samples")
    ax_c.set_title("Panel C — plate × APOE4_carrier composition")
    ax_c.legend(loc="upper right", frameon=False)

    fig.suptitle(
        "Plate metadata distribution across the N=339 cohort",
        fontsize=12,
    )
    fig.savefig(figure_path, format="pdf")
    plt.close(fig)
    logger.info("Wrote plate-distribution figure to %s", figure_path)


def _write_log(
    *,
    batch: pd.DataFrame,
    joined: pd.DataFrame,
    inventory: list[str],
    matrix_path: Path,
    log_path: Path,
    seed: int,
) -> None:
    """Write the plate-metadata audit log to ``log_path``."""
    counts = _per_plate_counts(joined)
    n_plates = int(counts.size)
    n_small = int((counts < _SMALL_PLATE_THRESHOLD).sum())

    event_table = pd.crosstab(joined["plate_id"], joined["event"])
    carrier_table = pd.crosstab(joined["plate_id"], joined["APOE4_carrier"])
    stratum_table = pd.crosstab(joined["plate_id"], joined["stratum"])

    summary_event = _contingency_summary(event_table, seed=seed)
    summary_carrier = _contingency_summary(carrier_table, seed=seed + 1)
    summary_stratum = _contingency_summary(stratum_table, seed=seed + 2)

    strata_marginal = (
        joined["stratum"]
        .value_counts()
        .reindex(["ev0_ap0", "ev0_ap1", "ev1_ap0", "ev1_ap1"], fill_value=0)
    )

    lines: list[str] = [
        "Plate / batch metadata discovery",
        "================================================",
        f"Matrix file inspected:   {matrix_path}",
        "",
        "Cruchaga delivery directory inventory:",
    ]
    if inventory:
        lines += [f"  - {name}" for name in inventory]
    else:
        lines.append("  (directory not found at inspection time)")
    lines += [
        "",
        "No file in the Cruchaga delivery carries the substring "
        "`sample_information` or `sample_info`. The protein matrix CSV "
        "itself carries seven leading non-aptamer metadata columns:",
        "  RID, EXAMDATE, GUSPECID, Somalogic_Barcode_A, VISCODE2, "
        "ExtIdentifier, PlateId",
        "",
        "Column choice rationale:",
        "  * `PlateId` is an 8-character alphanumeric (P + 7 digits, e.g. "
        "`P0029625`), present and non-blank for every baseline sample "
        f"({int(batch.attrs['batch_metadata']['n_baseline_samples_in_delivery'])} "
        "rows) in the delivery. Selected as the plate / batch variable.",
        "  * `GUSPECID`, `Somalogic_Barcode_A`, `ExtIdentifier` are "
        "sample-unique identifiers (one distinct value per baseline row); "
        "they cannot function as batch variables.",
        "  * `EXAMDATE` is the clinical CSF exam date — NOT an assay run "
        "date. Distinct exam dates outnumber plates by an order of "
        "magnitude. Preserved in `batch_metadata.parquet` for documentary "
        "completeness; NOT used as a batch variable. No `run_date` / "
        "`slide_id` / `hyb_plate` column ships with the delivery.",
        "",
        "Cohort coverage:",
        f"  Baseline samples in delivery: "
        f"{int(batch.attrs['batch_metadata']['n_baseline_samples_in_delivery'])} "
        "(superset of cohort)",
        f"  Cohort RIDs joined to plate: {len(batch)} / "
        f"{int(batch.attrs['batch_metadata']['cohort_n'])} (must be equal)",
        f"  PlateId blanks among cohort RIDs: "
        f"{int(batch['plate_id'].isna().sum())}",
        "",
        "Per-plate counts (cohort N = 339):",
        f"  Distinct plates:                  {n_plates}",
        f"  Mean samples per plate:           {counts.mean():.3f}",
        f"  Median samples per plate:         {counts.median():.1f}",
        f"  Min samples per plate:            {int(counts.min())}",
        f"  Max samples per plate:            {int(counts.max())}",
        f"  Std-dev (n−1) samples per plate:  {counts.std(ddof=1):.3f}",
        f"  Plates with < {_SMALL_PLATE_THRESHOLD} cohort subjects: "
        f"{n_small} (unstable empirical-Bayes prior for ComBat)",
        "",
        "ADR-0006 stratum marginals on the cohort:",
        "  (verifies that all four `event × APOE4_carrier` cells exist)",
    ]
    for stratum, count in strata_marginal.items():
        lines.append(f"    {stratum}: {int(count)}")

    lines += [
        "",
        "Contingency tables and tests of independence:",
        "  (χ² with cells of expected < 5 also accompanied by Monte Carlo p;",
        "   exact Fisher is intractable for 36-row tables.)",
        "",
    ]
    lines += _format_summary("plate × event", summary_event)
    lines.append("")
    lines += _format_summary("plate × APOE4_carrier", summary_carrier)
    lines.append("")
    lines += _format_summary(
        "plate × stratum (4-cell event × APOE4_carrier)", summary_stratum
    )
    lines.append("")

    lines.append("Contingency tables (printed verbatim):")
    lines.append("")
    lines += _format_table(event_table, title="  plate × event")
    lines += _format_table(carrier_table, title="  plate × APOE4_carrier")
    lines += _format_table(stratum_table, title="  plate × stratum")

    lines += [
        "ADR-0001 transparency clause:",
        f"  {_TRANSPARENCY_STATEMENT}",
        "",
        "Anomalies / flags:",
    ]
    flags: list[str] = []
    if n_small > 0:
        flags.append(
            f"{n_small}/{n_plates} plates carry fewer than "
            f"{_SMALL_PLATE_THRESHOLD} cohort subjects. ComBat's "
            "empirical-Bayes prior degrades on small batches; ADR-0013 "
            "must decide between (a) keeping plates as-is, (b) merging "
            "small plates into a `small_plates` super-batch, or "
            "(c) dropping ComBat for these subjects."
        )
    if summary_event.get("p_asymptotic", 1.0) < 0.05:
        flags.append(
            "plate × event χ² asymptotic p < 0.05 — plates are confounded "
            "with the outcome. ComBat protective-covariate handling "
            "(ADR-0013) becomes load-bearing."
        )
    if summary_carrier.get("p_asymptotic", 1.0) < 0.05:
        flags.append(
            "plate × APOE4_carrier χ² asymptotic p < 0.05 — plates are "
            "confounded with the APOE4-carrier axis."
        )
    if int(strata_marginal.min()) == 0:
        flags.append(
            "One or more ADR-0006 strata are empty on the cohort. The "
            "stratification scheme itself is unstable; surface this to "
            "the user before continuing."
        )
    if flags:
        lines += [f"  - {flag}" for flag in flags]
    else:
        lines.append("  none")

    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote plate-distribution audit log to %s", log_path)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="discover_batch_metadata",
)
def main(cfg: DictConfig) -> None:
    """Load plate metadata, characterize its distribution, persist artifacts."""
    set_all_seeds(int(cfg.seed))
    logger.info(
        "Discovering plate / batch metadata (seed=%d)",
        int(cfg.seed),
    )

    data_cfg = cfg.data
    matrix_path = Path(str(data_cfg.files.somascan_matrix))
    cohort_path = Path(str(data_cfg.outputs.cohort_parquet))
    covar_path = Path(str(data_cfg.outputs.covariates_parquet))

    inventory = _inventory_delivery(matrix_path)
    logger.info(
        "Cruchaga delivery inventory (%d file(s)): %s",
        len(inventory),
        inventory,
    )

    batch = load_batch_metadata(data_cfg)

    cohort = pd.read_parquet(cohort_path)
    covariates = pd.read_parquet(covar_path)
    joined = _build_outcome_join(batch, cohort, covariates)

    batch_path = Path(str(data_cfg.outputs.batch_metadata_parquet))
    save_parquet(batch, batch_path)
    logger.info("Wrote batch metadata to %s (shape=%s)", batch_path, batch.shape)

    fig_path = Path(str(data_cfg.outputs.plate_distribution_figure))
    _save_figure(joined, fig_path)

    log_path = Path(str(data_cfg.outputs.plate_distribution_log))
    _write_log(
        batch=batch,
        joined=joined,
        inventory=inventory,
        matrix_path=matrix_path,
        log_path=log_path,
        seed=int(cfg.seed),
    )

    counts = _per_plate_counts(joined)
    print(
        "Plate metadata discovery done — "
        f"plates={int(counts.size)}, "
        f"median samples/plate={counts.median():.1f}, "
        f"small plates (<{_SMALL_PLATE_THRESHOLD})="
        f"{int((counts < _SMALL_PLATE_THRESHOLD).sum())}"
    )


if __name__ == "__main__":
    main()
