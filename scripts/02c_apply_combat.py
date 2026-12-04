"""Entry point: parametric reference-based ComBat (ADR-0013 + ADR-0014).

Reads the composition config ``configs/apply_combat.yaml`` (base + ADNI
data), loads ``data/interim/somascan_log2.parquet``,
``batch_metadata.parquet``, and ``covariates_baseline.parquet``,
constructs a single canonical 80/20 stratified-shuffle demo split on the
4-cell ``event × APOE4_carrier`` axis (per ADR-0006), and invokes
:func:`tfm.data.preprocessing.apply_combat` once on that split.

Outputs (all under ``reports/``):

* ``reports/figures/stage2_combat_pca_v1.pdf`` — two-panel PCA scatter
  (train fold), colored by plate, pre vs. post ComBat; Spanish labels and a
  5.9 in text width (the unversioned ``stage2_combat_pca.pdf`` is an earlier
  version of the same figure).
* ``reports/logs/combat_variance_decomposition.txt`` — TSV with per-protein
  one-way ANOVA variance decomposition (plate factor, event factor), averaged
  across proteins; one row per (fold, stage).
* ``reports/logs/combat_novel_batches.txt`` — TSV listing any test plates
  absent from the train fold. May be empty on the 80/20 demo split.
* ``reports/logs/combat_audit.txt`` — human-readable audit log: input
  shapes, demo-split composition, reference batch, novel-batch summary,
  NaN-mask preservation check, variance decomposition headline.

Methodology notes (read alongside ADR-0014):

* The ``apply_combat`` contract is fully validated by the seven unit tests
  in ``tests/test_preprocessing.py``; the 80/20 demo split here is for
  diagnostic verification only and is regenerated at every run, never
  persisted as a project artifact. The fold pipeline
  (:mod:`tfm.data.fold_pipeline`) re-invokes ``apply_combat`` per fold.
* PCA panels impute NaN cells with per-protein medians (computed
  per-fold for diagnostic plotting only). This imputation is local
  to the figure and does not propagate into the parameter estimation
  in ``apply_combat`` (which has its own internal NaN handling and
  restores the input mask on the output).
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
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import StratifiedShuffleSplit  # noqa: E402

from tfm.data.preprocessing import apply_combat  # noqa: E402
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

# Pre-flight invariants on the log2 matrix and batch-metadata inputs.
_EXPECTED_LOG2_SHAPE: tuple[int, int] = (339, 7005)
_BATCH_COLUMN: str = "plate_id"

_PRAGMATIC_ORDERING_NOTE: str = (
    "`apply_combat` is re-invoked per fold by the fold pipeline "
    "(`tfm.data.fold_pipeline`) of the nested CV; this 80/20 split "
    "is for diagnostic verification "
    "only and is regenerated, not persisted as a project artifact."
)


def _join_event_apoe(cohort: pd.DataFrame, covariates: pd.DataFrame) -> pd.DataFrame:
    """Join ``event`` from cohort and ``apoe4`` from covariates, RID-indexed.

    Mirrors the join pattern in ``scripts/02b_discover_batch_metadata.py``:
    ``event`` lives in ``cohort.parquet``; ``apoe4`` lives in
    ``covariates_baseline.parquet``. Returns a single RID-indexed
    DataFrame with both columns, used as the stratification source for
    the demo split and the variance decomposition.

    Args:
        cohort: ``cohort.parquet`` — must carry ``RID`` and ``event``.
        covariates: ``covariates_baseline.parquet`` — must carry ``RID``
            and ``apoe4``.

    Returns:
        DataFrame indexed by RID, columns ``event`` (int) and
        ``APOE4_carrier`` (int, ``apoe4 > 0``).
    """
    cohort_idx = cohort.set_index(cohort["RID"].astype(int))
    cov_idx = covariates.set_index(covariates["RID"].astype(int))
    if "event" not in cohort_idx.columns:
        raise ValueError("cohort.parquet must carry 'event'.")
    if "apoe4" not in cov_idx.columns:
        raise ValueError("covariates_baseline.parquet must carry 'apoe4'.")
    missing = cohort_idx.index.difference(cov_idx.index)
    if len(missing):
        raise ValueError(
            "Cohort RIDs absent from covariates_baseline.parquet: "
            f"{sorted(missing.tolist())[:10]}"
        )
    apoe4 = cov_idx.loc[cohort_idx.index, "apoe4"]
    if apoe4.isna().any():
        n_nan = int(apoe4.isna().sum())
        raise ValueError(
            f"{n_nan} subject(s) have NaN apoe4; cannot derive APOE4_carrier."
        )
    out = pd.DataFrame(
        {
            "event": cohort_idx["event"].astype(int),
            "APOE4_carrier": (apoe4.astype(int) > 0).astype(int),
        },
        index=cohort_idx.index,
    )
    out.index.name = "RID"
    return out


def _build_demo_split(
    strat_df: pd.DataFrame,
    *,
    test_size: float,
    seed: int,
) -> tuple[pd.Index, pd.Index]:
    """Construct the 80/20 demo split on the 4-cell `event × APOE4_carrier` axis.

    Stratification follows ADR-0006: APOE4 is dichotomized to
    ``APOE4_carrier = (apoe4 > 0)`` and crossed with ``event``. The
    split is a single ``StratifiedShuffleSplit`` draw with
    ``random_state = seed``; no fold accumulation.

    Args:
        strat_df: RID-indexed DataFrame from :func:`_join_event_apoe`
            with ``event`` and ``APOE4_carrier`` columns.
        test_size: Test-fold proportion (e.g. ``0.20``).
        seed: Seed for the shuffle split (mirrors the global config seed).

    Returns:
        ``(train_idx, test_idx)``: pandas Index objects of RIDs.
    """
    stratum = strat_df["event"].to_numpy() * 2 + strat_df["APOE4_carrier"].to_numpy()
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    rids = np.asarray(strat_df.index, dtype=int)
    train_pos, test_pos = next(splitter.split(rids, stratum))
    train_idx = pd.Index(rids[train_pos], name="RID")
    test_idx = pd.Index(rids[test_pos], name="RID")
    return train_idx, test_idx


def _stratum_table(
    strat_df: pd.DataFrame, train_idx: pd.Index, test_idx: pd.Index
) -> pd.DataFrame:
    """Counts per `event × APOE4_carrier` stratum cell in train and test."""
    cov_local = pd.DataFrame(
        {
            "event": strat_df["event"].astype(int),
            "carrier": strat_df["APOE4_carrier"].astype(int),
        }
    )
    cov_local["stratum"] = (
        "ev" + cov_local["event"].astype(str) + "_ap" + cov_local["carrier"].astype(str)
    )
    table = (
        pd.DataFrame(
            {
                "train": cov_local.loc[train_idx, "stratum"].value_counts(),
                "test": cov_local.loc[test_idx, "stratum"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    return table.reindex(["ev0_ap0", "ev0_ap1", "ev1_ap0", "ev1_ap1"], fill_value=0)


def _variance_decomposition(
    X: pd.DataFrame,
    factor: pd.Series,
) -> float:
    """Per-protein one-way ANOVA η² averaged across proteins.

    For each protein column ``p`` in ``X`` (rows with NaN dropped
    pairwise with ``factor``), compute
    ``η²_p = SS_between / SS_total`` for the categorical predictor
    ``factor`` (here: ``plate_id`` or ``event``). Return the mean η²
    across proteins, expressed as a percentage.

    Proteins with zero total variance are skipped to avoid division by
    zero; a count of skipped proteins is logged.

    Args:
        X: Train-fold protein matrix (any scale).
        factor: Categorical factor per row of ``X`` (e.g. plate ids,
            event flags).

    Returns:
        ``100 * mean(η²)`` across proteins with non-zero total variance.
    """
    factor = factor.loc[X.index].astype("string")
    factor_codes, _ = pd.factorize(factor)
    n_proteins = X.shape[1]
    eta2_values = np.full(n_proteins, np.nan, dtype=float)

    values = X.to_numpy()
    for g in range(n_proteins):
        col = values[:, g]
        mask = ~np.isnan(col)
        if mask.sum() < 2:
            continue
        col_masked = col[mask]
        codes_masked = factor_codes[mask]
        grand_mean = col_masked.mean()
        ss_total = float(np.sum((col_masked - grand_mean) ** 2))
        if ss_total <= 0.0:
            continue
        ss_between = 0.0
        for level in np.unique(codes_masked):
            group = col_masked[codes_masked == level]
            if group.size == 0:
                continue
            ss_between += group.size * (group.mean() - grand_mean) ** 2
        eta2_values[g] = ss_between / ss_total
    n_skipped = int(np.isnan(eta2_values).sum())
    if n_skipped:
        logger.info(
            "variance_decomposition: skipped %d/%d protein(s) with zero or "
            "undefined total variance.",
            n_skipped,
            n_proteins,
        )
    return 100.0 * float(np.nanmean(eta2_values))


def _make_pca_figure(
    X_train_pre: pd.DataFrame,
    X_train_post: pd.DataFrame,
    plate_train: pd.Series,
    *,
    figure_path: Path,
    legend_top_plates: int,
) -> None:
    """Two-panel PCA scatter: pre vs post ComBat on the train fold.

    PCA imputation is local to this figure: per-protein medians, computed
    on the same matrix being plotted. This is not feedback into the
    pipeline — the figure only.

    Args:
        X_train_pre: Train matrix before ComBat.
        X_train_post: Train matrix after ComBat.
        plate_train: Plate label per row.
        figure_path: Destination PDF.
        legend_top_plates: Number of plates to color individually in the
            legend; the remainder are aggregated as gray "other".
    """
    plate_counts = plate_train.value_counts()
    top_plates = plate_counts.head(legend_top_plates).index.tolist()
    cmap = plt.get_cmap("tab10")
    plate_to_color = {p: cmap(i % 10) for i, p in enumerate(top_plates)}
    grey = (0.55, 0.55, 0.55, 0.6)
    colors_train = np.array(
        [plate_to_color[p] if p in plate_to_color else grey for p in plate_train],
        dtype=object,
    )

    def _pca_proj(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        medians = X.median(axis=0, skipna=True)
        Xi = X.fillna(medians).to_numpy()
        pca = PCA(n_components=2, random_state=0)
        return pca.fit_transform(Xi), pca.explained_variance_ratio_

    def _pct(x: float) -> str:
        return f"{100.0 * x:.1f}".replace(".", ",")

    proj_pre, var_pre = _pca_proj(X_train_pre)
    proj_post, var_post = _pca_proj(X_train_post)

    # Report version: Spanish labels, a 5.9 in text width and matching font
    # sizes; the PCA itself is unchanged.
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5})
    ensure_dir(figure_path.parent)
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7), constrained_layout=True)

    for ax, proj, var, title in (
        (axes[0], proj_pre, var_pre, "(a) Antes de ComBat"),
        (axes[1], proj_post, var_post, "(b) Después de ComBat"),
    ):
        for p in top_plates:
            mask = (plate_train == p).to_numpy()
            ax.scatter(
                proj[mask, 0],
                proj[mask, 1],
                s=7,
                color=plate_to_color[p],
                label=p,
                edgecolor="white",
                linewidth=0.2,
            )
        other_mask = (~plate_train.isin(top_plates)).to_numpy()
        if other_mask.any():
            ax.scatter(
                proj[other_mask, 0],
                proj[other_mask, 1],
                s=6,
                color=grey,
                label="otras",
                edgecolor="white",
                linewidth=0.2,
            )
        ax.set_xlabel(f"PC1 ({_pct(var[0])} %)", fontsize=6.8)
        ax.set_ylabel(f"PC2 ({_pct(var[1])} %)", fontsize=6.8)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.tick_params(labelsize=6.4, length=3, width=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", frameon=False, fontsize=5.6,
        ncol=6, title="Placa (las 10 con más pacientes de entrenamiento)",
        title_fontsize=6.0, markerscale=1.6,
    )  # fmt: skip
    fig.savefig(figure_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    logger.info("Wrote ComBat PCA figure to %s", figure_path)
    # Unused local — silence type-checker warning without removing the
    # explicit color mapping.
    _ = colors_train


def _write_variance_log(
    *,
    fold: str,
    pre_plate: float,
    pre_event: float,
    post_plate: float,
    post_event: float,
    log_path: Path,
) -> None:
    """Write the variance-decomposition TSV (one row per stage)."""
    ensure_dir(log_path.parent)
    lines = [
        "fold\tstage\tvar_explained_plate_pct\tvar_explained_event_pct",
        f"{fold}\tpre\t{pre_plate:.4f}\t{pre_event:.4f}",
        f"{fold}\tpost\t{post_plate:.4f}\t{post_event:.4f}",
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote variance decomposition to %s", log_path)


def _write_novel_batches_log(
    *, fold: str, novel: list[tuple[str, int]], log_path: Path
) -> None:
    """Write the novel-batches TSV (one row per novel plate)."""
    ensure_dir(log_path.parent)
    lines = ["fold\tplate_id\tn_affected"]
    if novel:
        for plate_id, n in novel:
            lines.append(f"{fold}\t{plate_id}\t{n}")
    else:
        lines.append(f"# no novel-batch occurrences observed in {fold} split")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote novel-batches log to %s (%d entries)", log_path, len(novel))


def _write_audit_log(
    *,
    log_path: Path,
    input_paths: dict[str, Path],
    input_shapes: dict[str, tuple[int, int]],
    stratum_table: pd.DataFrame,
    ref_batch: str,
    n_ref_train: int,
    novel: list[tuple[str, int]],
    internal_imputation: bool,
    nan_mask_preserved_train: bool,
    nan_mask_preserved_test: bool,
    pre_plate_pct: float,
    post_plate_pct: float,
    pre_event_pct: float,
    post_event_pct: float,
    eb_iterations: dict[str, int],
) -> None:
    """Write the human-readable ComBat audit log."""
    ensure_dir(log_path.parent)
    lines: list[str] = [
        "Reference-based parametric ComBat audit",
        "===================================================",
        "",
        "Pragmatic ordering note:",
        f"  {_PRAGMATIC_ORDERING_NOTE}",
        "",
        "Library / implementation:",
        "  ComBat implemented in-tree (src/tfm/data/preprocessing.py) per",
        "  ADR-0014 (supersedes ADR-0013 decision #5). Algorithm: Johnson,",
        "  Li & Rabinovic (Biostatistics 2007), parametric mode, with the",
        "  sva-style reference-batch extension. No `inmoose` / `pycombat` /",
        "  `neuroCombat` dependency.",
        "",
        "Source files inspected:",
    ]
    for name, path in input_paths.items():
        size = path.stat().st_size if path.exists() else -1
        shape = input_shapes.get(name)
        shape_repr = f", shape {shape}" if shape is not None else ""
        lines.append(f"  - {name}: {path} ({size:,} bytes{shape_repr})")
    lines += [
        "",
        "80/20 demo split composition (event × APOE4_carrier stratum):",
    ]
    lines.append(stratum_table.to_string())
    lines += [
        "",
        "Reference batch (largest-train-plate heuristic):",
        f"  ref_batch = {ref_batch!r}  (n_train_samples = {n_ref_train})",
        "",
        f"Novel test plates observed in this split: {len(novel)}",
    ]
    if novel:
        for plate_id, n in novel:
            lines.append(f"  - {plate_id} (n_affected = {n})")
    lines += [
        "",
        "NaN handling:",
        f"  Internal median imputation activated: {internal_imputation}",
        f"  Train NaN-mask preserved exactly:    {nan_mask_preserved_train}",
        f"  Test  NaN-mask preserved exactly:    {nan_mask_preserved_test}",
        "",
        "Variance decomposition (train fold, average η² × 100):",
        f"  Plate factor  — pre: {pre_plate_pct:.4f}%   post: {post_plate_pct:.4f}%",
        f"  Event factor  — pre: {pre_event_pct:.4f}%   post: {post_event_pct:.4f}%",
        "",
        "EB convergence (iteration count per non-reference batch):",
    ]
    if eb_iterations:
        for plate_id in sorted(eb_iterations):
            lines.append(f"  {plate_id}: {eb_iterations[plate_id]} iter(s)")
    else:
        lines.append("  (no EB iterations recorded — all non-ref batches degenerate?)")
    lines += [
        "",
        "Anti-leakage contract:",
        "  - Function signature keeps (X_train, batch_train) and (X_test, batch_test)",
        "    as separate arguments. Internal fit/apply split is enforced via the",
        "    private `_fit_combat_params` / `_apply_combat_params` helpers.",
        "  - test_combat_no_leakage exercises the contract on synthetic data;",
        "    test_combat_signature_separates_train_and_test guards the API.",
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote ComBat audit log to %s", log_path)


@hydra.main(version_base=None, config_path="../configs", config_name="apply_combat")
def main(cfg: DictConfig) -> None:
    """Run the ComBat demo: 80/20 split + apply_combat + diagnostics."""
    set_all_seeds(int(cfg.seed))
    logger.info(
        "Applying parametric reference-based ComBat (seed=%d)",
        int(cfg.seed),
    )

    data_cfg = cfg.data
    log2_path = Path(str(data_cfg.outputs.somascan_log2_parquet))
    batch_path = Path(str(data_cfg.outputs.batch_metadata_parquet))
    covar_path = Path(str(data_cfg.outputs.covariates_parquet))
    cohort_path = Path(str(data_cfg.outputs.cohort_parquet))

    logger.info("Reading inputs:")
    logger.info("  somascan_log2:    %s", log2_path)
    logger.info("  batch_metadata:   %s", batch_path)
    logger.info("  covariates:       %s", covar_path)
    logger.info("  cohort:           %s", cohort_path)

    X = pd.read_parquet(log2_path)
    batch = pd.read_parquet(batch_path)
    covariates = pd.read_parquet(covar_path)
    cohort = pd.read_parquet(cohort_path)

    if X.shape != _EXPECTED_LOG2_SHAPE:
        raise ValueError(
            f"ComBat pre-flight: somascan_log2.parquet shape {X.shape} "
            f"!= expected {_EXPECTED_LOG2_SHAPE} (ADR-0009 N=339, "
            "ADR-0005 7,005 analytes). Upstream drift — investigate."
        )
    if _BATCH_COLUMN not in batch.columns:
        raise ValueError(
            f"batch_metadata.parquet is missing the {_BATCH_COLUMN!r} column."
        )

    plate_full = batch[_BATCH_COLUMN].astype("string")
    plate_full.index = batch.index.astype(int)
    plate_full.index.name = "RID"

    # Join event (from cohort.parquet) and apoe4 (from covariates) for
    # stratification and variance decomposition.
    strat_df = _join_event_apoe(cohort, covariates)

    # Build the 80/20 demo split.
    train_idx, test_idx = _build_demo_split(
        strat_df,
        test_size=float(cfg.combat_demo_split.test_size),
        seed=int(cfg.seed),
    )
    logger.info(
        "80/20 demo split: n_train=%d, n_test=%d (test_size=%.2f, random_state=%d)",
        len(train_idx),
        len(test_idx),
        float(cfg.combat_demo_split.test_size),
        int(cfg.seed),
    )

    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]
    batch_train = plate_full.loc[train_idx]
    batch_test = plate_full.loc[test_idx]

    # Run ComBat.
    X_train_adj, X_test_adj = apply_combat(
        X_train, batch_train, X_test, batch_test, ref_batch=None
    )
    params = X_train_adj.attrs["combat_params"]
    ref_batch = str(params["ref_batch"])
    n_ref_train = int((batch_train == ref_batch).sum())
    eb_iterations = dict(params["eb_iterations"])
    internal_imputation = bool(params["internal_imputation"])
    logger.info(
        "ComBat fit done: ref_batch=%r (n_ref_train=%d), internal_imputation=%s",
        ref_batch,
        n_ref_train,
        internal_imputation,
    )

    # Novel-batch summary on the demo split.
    train_plate_set = set(batch_train.unique().tolist())
    novel: list[tuple[str, int]] = []
    test_plate_counts = batch_test.value_counts()
    for plate_id, n in test_plate_counts.items():
        if plate_id not in train_plate_set:
            novel.append((str(plate_id), int(n)))

    # NaN-mask preservation check.
    nan_mask_preserved_train = bool(
        (X_train.isna().to_numpy() == X_train_adj.isna().to_numpy()).all()
    )
    nan_mask_preserved_test = bool(
        (X_test.isna().to_numpy() == X_test_adj.isna().to_numpy()).all()
    )

    # Variance decomposition (train fold only, pre/post).
    event_series = strat_df.loc[train_idx, "event"].astype(int).astype("string")
    pre_plate = _variance_decomposition(X_train, batch_train)
    pre_event = _variance_decomposition(X_train, event_series)
    post_plate = _variance_decomposition(X_train_adj, batch_train)
    post_event = _variance_decomposition(X_train_adj, event_series)
    logger.info(
        "Variance decomposition: plate pre=%.4f%%, post=%.4f%%; "
        "event pre=%.4f%%, post=%.4f%%",
        pre_plate,
        post_plate,
        pre_event,
        post_event,
    )

    # PCA figure.
    fig_path = Path(str(data_cfg.outputs.combat_pca_figure))
    _make_pca_figure(
        X_train,
        X_train_adj,
        batch_train,
        figure_path=fig_path,
        legend_top_plates=int(cfg.combat_demo_split.pca_legend_top_plates),
    )

    # Logs.
    variance_log_path = Path(str(data_cfg.outputs.combat_variance_log))
    _write_variance_log(
        fold="demo80_20",
        pre_plate=pre_plate,
        pre_event=pre_event,
        post_plate=post_plate,
        post_event=post_event,
        log_path=variance_log_path,
    )
    novel_log_path = Path(str(data_cfg.outputs.combat_novel_batches_log))
    _write_novel_batches_log(fold="demo80_20", novel=novel, log_path=novel_log_path)

    stratum_table = _stratum_table(strat_df, train_idx, test_idx)
    audit_log_path = Path(str(data_cfg.outputs.combat_audit_log))
    _write_audit_log(
        log_path=audit_log_path,
        input_paths={
            "somascan_log2": log2_path,
            "batch_metadata": batch_path,
            "covariates_baseline": covar_path,
        },
        input_shapes={
            "somascan_log2": X.shape,
            "batch_metadata": batch.shape,
            "covariates_baseline": covariates.shape,
        },
        stratum_table=stratum_table,
        ref_batch=ref_batch,
        n_ref_train=n_ref_train,
        novel=novel,
        internal_imputation=internal_imputation,
        nan_mask_preserved_train=nan_mask_preserved_train,
        nan_mask_preserved_test=nan_mask_preserved_test,
        pre_plate_pct=pre_plate,
        post_plate_pct=post_plate,
        pre_event_pct=pre_event,
        post_event_pct=post_event,
        eb_iterations=eb_iterations,
    )

    print(
        "ComBat demo done — "
        f"ref_batch={ref_batch} (n_train={n_ref_train}); "
        f"novel_plates={len(novel)}; "
        f"plate var pre/post = {pre_plate:.3f}%/{post_plate:.3f}%; "
        f"event var pre/post = {pre_event:.3f}%/{post_event:.3f}%"
    )


if __name__ == "__main__":
    main()
