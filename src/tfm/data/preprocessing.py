"""SomaScan loading and preprocessing primitives.

Loading (`load_somascan`) is intentionally fold-agnostic: it inherits the
Cruchaga lab post-QC matrix as-is (ADR-0004), drops only non-human and
non-protein analytes (ADR-0005), and computes no statistics over the protein
matrix. All statistical transforms (log2, ComBat, scaling, imputation and the
removal of the first principal component) live in the later steps below
and are fit per-fold to keep the anti-leakage guarantee. Models never chain
them by hand: they call ``tfm.data.fold_pipeline.preprocess_fold``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.utils.logging import get_logger

logger = get_logger(__name__)


# Cruchaga CSF SomaScan 7K matrix metadata columns; everything else in the
# matrix is an analyte column whose name is the manifest's `Analytes` value.
_MATRIX_METADATA_COLUMNS: tuple[str, ...] = (
    "RID",
    "EXAMDATE",
    "GUSPECID",
    "Somalogic_Barcode_A",
    "VISCODE2",
    "ExtIdentifier",
    "PlateId",
)

# Manifest columns that must exist before any filter logic runs.
_REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "Analytes",
    "SeqId",
    "UniProt",
    "EntrezGeneID",
    "EntrezGeneSymbol",
    "Target",
    "Organism",
    "Type",
    "Dilution",
    "NormGroup",
)


def _is_blank(series: pd.Series) -> pd.Series:
    """Return a boolean mask of NaN-or-empty-string entries (post strip)."""
    as_str = series.astype("string").str.strip()
    return as_str.isna() | (as_str == "") | (as_str.str.lower() == "nan")


def load_somascan(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Cruchaga lab CSF SomaScan 7K data, inheriting upstream QC.

    Restricts the delivered matrix to the cohort baseline
    (``VISCODE2 == 'bl'`` AND ``RID ∈ cohort.RID``) and the analyte manifest
    to ``Organism == 'Human'`` AND ``Type == 'Protein'`` per ADR-0005.
    Multi-UniProt and ungeneable aptamers are intentionally KEPT in the
    matrix; their pathway-mask treatment is the job of the pathway mapping
    (also ADR-0005).

    This function is fold-agnostic by design: it computes NO statistics
    over the protein matrix (no ``.mean()``, ``.std()``, ``.median()``,
    ``.fillna()``, scaling, imputation, or sklearn ``.fit``). All
    statistical transforms live in the later steps and are fit per-fold to
    preserve the anti-leakage guarantee.

    Args:
        cfg: Hydra config exposing ``files.somascan_matrix``,
            ``files.somascan_manifest``, ``outputs.cohort_parquet``,
            ``cohort.somascan_visit_col`` and ``cohort.baseline_visit_code``.

    Returns:
        ``(X, aptamer_meta)`` where:

        * ``X`` is a ``pandas.DataFrame`` indexed by ``RID``
          (``index.name == 'RID'``), columns labelled by ``SeqId``
          (``columns.name == 'SeqId'``), shape ``(339, 7005)``, dtype
          float (raw RFU). NaN cells from the upstream IQR-outlier
          replacement (≈ 1.93%) are preserved.
        * ``aptamer_meta`` is a ``pandas.DataFrame`` indexed by ``SeqId``,
          one row per retained analyte (7,005), preserving every other
          manifest column (``Analytes``, ``UniProt``,
          ``EntrezGeneSymbol``, ``EntrezGeneID``, ``Target``,
          ``Organism``, ``Type``, ``Dilution``, ``NormGroup``,
          ``TargetFullName``, ``SomaId``, ``SeqIdVersion``, ``Units``).

        ``X.attrs['somascan_qc']`` carries the structural counts the
        loading QC log needs (baseline-pre-intersection sample count,
        cohort RIDs missing from the SomaScan delivery, per-filter drop
        counts, NormGroup distribution, multi-UniProt and ungeneable
        counts, NaN-cell count). Per-NormGroup median RFU is intentionally
        NOT computed here so the ``.median()`` ban for protein columns
        holds verbatim; the orchestration script computes that summary
        outside the loader.

    Raises:
        ValueError: On any structural inconsistency that would silently
            corrupt downstream stages — duplicated baseline rows for a
            cohort RID, missing cohort RIDs in the SomaScan baseline
            delivery, an analyte count after Organism/Type filtering
            that does not equal exactly 7,005, or analyte-name
            mismatches between matrix and manifest.
    """
    matrix_path = Path(str(cfg.files.somascan_matrix))
    manifest_path = Path(str(cfg.files.somascan_manifest))
    cohort_path = Path(str(cfg.outputs.cohort_parquet))
    visit_col = str(cfg.cohort.somascan_visit_col)
    baseline_code = str(cfg.cohort.baseline_visit_code)

    logger.info("Loading SomaScan matrix from %s", matrix_path)
    matrix = pd.read_csv(matrix_path, low_memory=False)
    logger.info(
        "Raw matrix shape: %d samples × %d columns (%d analyte columns)",
        len(matrix),
        matrix.shape[1],
        matrix.shape[1] - len(_MATRIX_METADATA_COLUMNS),
    )

    missing_meta_cols = [c for c in _MATRIX_METADATA_COLUMNS if c not in matrix.columns]
    if missing_meta_cols:
        raise ValueError(
            "Cruchaga matrix is missing expected metadata columns: "
            f"{missing_meta_cols}. Likely cause: a re-released delivery."
        )

    logger.info("Loading SomaScan manifest from %s", manifest_path)
    manifest = pd.read_csv(manifest_path, low_memory=False)

    missing_manifest_cols = [
        c for c in _REQUIRED_MANIFEST_COLUMNS if c not in manifest.columns
    ]
    if missing_manifest_cols:
        raise ValueError(
            "Cruchaga manifest is missing expected columns: "
            f"{missing_manifest_cols}."
        )

    logger.info("Loading cohort from %s", cohort_path)
    cohort = pd.read_parquet(cohort_path)
    cohort_rids: set[int] = set(cohort["RID"].astype(int).tolist())

    # ------------------------------------------------------------------
    # Sample-side filter: baseline visit, restricted to cohort RIDs.
    # ------------------------------------------------------------------
    matrix["RID"] = matrix["RID"].astype(int)
    baseline_mask = matrix[visit_col] == baseline_code
    baseline_matrix = matrix.loc[baseline_mask].copy()
    n_baseline_samples = int(len(baseline_matrix))
    logger.info(
        "Baseline samples (VISCODE2 == %r) in delivery: %d",
        baseline_code,
        n_baseline_samples,
    )

    # Cohort RIDs missing from the baseline delivery — must be 0.
    baseline_rids: set[int] = set(baseline_matrix["RID"].tolist())
    missing_in_delivery: list[int] = sorted(cohort_rids - baseline_rids)
    if missing_in_delivery:
        raise ValueError(
            "Cohort RIDs absent from the Cruchaga baseline SomaScan "
            f"delivery: {missing_in_delivery}. The cohort builder enforces "
            "`has_somascan == True` so this should be impossible — "
            "the cohort and SomaScan delivery are out of sync."
        )

    cohort_matrix = baseline_matrix.loc[baseline_matrix["RID"].isin(cohort_rids)].copy()

    # Duplicate-RID guard at baseline.
    rid_counts = cohort_matrix["RID"].value_counts()
    duplicated_rids = sorted(rid_counts[rid_counts > 1].index.astype(int).tolist())
    if duplicated_rids:
        raise ValueError(
            "Multiple baseline SomaScan rows for cohort RIDs: "
            f"{duplicated_rids}. Refusing to silently pick one."
        )

    expected_n = len(cohort_rids)
    if len(cohort_matrix) != expected_n:
        raise ValueError(
            "After cohort-baseline intersection, expected "
            f"{expected_n} rows (one per cohort RID) but got "
            f"{len(cohort_matrix)}."
        )

    # ------------------------------------------------------------------
    # Analyte-side filter: Organism == 'Human' AND Type == 'Protein'
    # (ADR-0005).
    # ------------------------------------------------------------------
    org = manifest["Organism"].astype("string").str.strip()
    typ = manifest["Type"].astype("string").str.strip()

    non_human_mask = org != "Human"
    non_protein_mask = typ != "Protein"
    drop_mask = non_human_mask | non_protein_mask

    n_non_human = int(non_human_mask.sum())
    n_non_protein = int(non_protein_mask.sum())
    n_dropped = int(drop_mask.sum())
    n_analytes_total = int(len(manifest))
    n_analytes_kept = n_analytes_total - n_dropped

    logger.info(
        "Manifest filter: total=%d, non-human=%d, non-protein=%d, "
        "dropped=%d (union), kept=%d",
        n_analytes_total,
        n_non_human,
        n_non_protein,
        n_dropped,
        n_analytes_kept,
    )

    if n_analytes_kept != 7005:
        raise ValueError(
            "Analyte filter sanity check failed: after dropping "
            f"non-human ({n_non_human}) and non-protein "
            f"({n_non_protein}) analytes from {n_analytes_total} "
            f"manifest entries, expected 7,005 retained but got "
            f"{n_analytes_kept}. ADR-0004/0005 expectation breached — "
            "investigate the manifest before proceeding."
        )

    aptamer_meta_kept = manifest.loc[~drop_mask].copy().reset_index(drop=True)

    # ------------------------------------------------------------------
    # Restrict matrix columns to retained analytes; rename to SeqId.
    # ------------------------------------------------------------------
    analyte_to_seqid = dict(
        zip(
            aptamer_meta_kept["Analytes"].astype(str),
            aptamer_meta_kept["SeqId"].astype(str),
            strict=True,
        )
    )

    missing_in_matrix: list[str] = [
        a for a in analyte_to_seqid if a not in cohort_matrix.columns
    ]
    if missing_in_matrix:
        raise ValueError(
            "Manifest analytes absent from the matrix: "
            f"{missing_in_matrix[:5]} (+{max(0, len(missing_in_matrix) - 5)} "
            "more). Manifest/matrix mismatch — investigate."
        )

    analyte_columns_in_order: list[str] = list(analyte_to_seqid.keys())
    X = cohort_matrix.set_index("RID")[analyte_columns_in_order].copy()
    X.index = X.index.astype(int)
    X.index.name = "RID"
    X = X.rename(columns=analyte_to_seqid)
    X.columns.name = "SeqId"
    X = X.astype(float)

    # ------------------------------------------------------------------
    # Manifest output: SeqId-indexed, every column preserved.
    # ------------------------------------------------------------------
    aptamer_meta = aptamer_meta_kept.set_index("SeqId").copy()
    aptamer_meta.index = aptamer_meta.index.astype(str)

    # ------------------------------------------------------------------
    # Structural QC counts (no fitting on protein columns).
    # ------------------------------------------------------------------
    uniprot = aptamer_meta["UniProt"].astype("string")
    multi_uniprot_mask = uniprot.str.contains(r"[|,]", regex=True, na=False)
    n_multi_uniprot = int(multi_uniprot_mask.sum())

    n_no_uniprot = int(_is_blank(aptamer_meta["UniProt"]).sum())
    n_no_gene_symbol = int(_is_blank(aptamer_meta["EntrezGeneSymbol"]).sum())

    norm_group_counts: dict[str, int] = (
        aptamer_meta["NormGroup"].astype("string").value_counts(dropna=False).to_dict()
    )
    norm_group_counts = {str(k): int(v) for k, v in norm_group_counts.items()}

    nan_total = int(X.isna().to_numpy().sum())
    cell_total = int(X.shape[0]) * int(X.shape[1])
    nan_rate = float(nan_total) / float(cell_total) if cell_total else 0.0

    qc: dict[str, object] = {
        "matrix_path": str(matrix_path),
        "manifest_path": str(manifest_path),
        "n_baseline_samples_in_delivery": n_baseline_samples,
        "cohort_n": expected_n,
        "n_cohort_rids_missing_from_delivery": 0,
        "n_analytes_total": n_analytes_total,
        "n_dropped_non_human": n_non_human,
        "n_dropped_non_protein": n_non_protein,
        "n_dropped_union": n_dropped,
        "n_analytes_kept": n_analytes_kept,
        "n_no_uniprot": n_no_uniprot,
        "n_no_entrez_gene_symbol": n_no_gene_symbol,
        "n_multi_uniprot": n_multi_uniprot,
        "norm_group_counts": norm_group_counts,
        "n_nan_cells": nan_total,
        "n_total_cells": cell_total,
        "nan_rate": nan_rate,
        "matrix_shape": (int(X.shape[0]), int(X.shape[1])),
    }
    X.attrs["somascan_qc"] = qc

    logger.info(
        "load_somascan: X shape=%s, aptamer_meta shape=%s, NaN rate=%.4f%%",
        X.shape,
        aptamer_meta.shape,
        100.0 * nan_rate,
    )
    return X, aptamer_meta


def load_batch_metadata(cfg: DictConfig) -> pd.DataFrame:
    """Load sample-level plate / batch metadata for the cohort.

    Prerequisite for reference-based ComBat. The
    Cruchaga delivery exposes plate metadata in the leading non-aptamer
    columns of the protein matrix CSV (``RID``, ``EXAMDATE``, ``GUSPECID``,
    ``Somalogic_Barcode_A``, ``VISCODE2``, ``ExtIdentifier``, ``PlateId``);
    no separate sample-information file is shipped. Of those columns,
    ``PlateId`` is the only one carrying batch (plate-level) information.
    The remaining identifiers (``GUSPECID``, ``Somalogic_Barcode_A``,
    ``ExtIdentifier``) are one-to-one with the sample row and so cannot
    function as batch variables. ``EXAMDATE`` is the clinical CSF exam
    date — not the assay run date — and therefore is also not a batch
    variable; it is preserved here for documentary completeness and the
    batch-metadata log records the distinction explicitly.

    This loader is fold-agnostic and stat-free: it reads, filters, and
    renames columns; it computes no statistic over the protein matrix.

    Args:
        cfg: Hydra config exposing ``files.somascan_matrix``,
            ``outputs.cohort_parquet``, ``cohort.somascan_visit_col`` and
            ``cohort.baseline_visit_code``.

    Returns:
        A ``pandas.DataFrame`` indexed by ``RID`` (``index.name == 'RID'``),
        one row per cohort subject, with columns:

        * ``plate_id`` (str): SomaLogic plate identifier (8-char
          ``P``-prefix + 7 digits), never NaN.
        * ``examdate`` (str): clinical CSF exam date as delivered. NOT
          an assay run date and NOT used as a batch variable; carried
          through for downstream audit. ``EXAMDATE`` is sample-unique
          in practice.

        ``df.attrs['batch_metadata']`` is a dict with structural counts:
        baseline samples found in delivery, plate column name in the raw
        delivery, presence/absence of a run-date column, and the cohort
        size.

    Raises:
        ValueError: On any structural inconsistency that would silently
            corrupt downstream ComBat: missing ``PlateId`` column,
            duplicate baseline rows for a cohort RID, cohort RIDs absent
            from the baseline delivery, or NaN ``PlateId`` for any cohort
            RID.
    """
    matrix_path = Path(str(cfg.files.somascan_matrix))
    cohort_path = Path(str(cfg.outputs.cohort_parquet))
    visit_col = str(cfg.cohort.somascan_visit_col)
    baseline_code = str(cfg.cohort.baseline_visit_code)

    logger.info("Loading SomaScan matrix metadata from %s", matrix_path)
    metadata_cols = list(_MATRIX_METADATA_COLUMNS)
    matrix = pd.read_csv(matrix_path, usecols=metadata_cols, low_memory=False)
    logger.info(
        "Raw matrix metadata: %d rows × %d columns", len(matrix), matrix.shape[1]
    )

    missing_cols = [c for c in metadata_cols if c not in matrix.columns]
    if missing_cols:
        raise ValueError(
            "Cruchaga matrix is missing expected metadata columns: "
            f"{missing_cols}. Likely cause: a re-released delivery."
        )

    logger.info("Loading cohort from %s", cohort_path)
    cohort = pd.read_parquet(cohort_path)
    cohort_rids: set[int] = set(cohort["RID"].astype(int).tolist())

    matrix["RID"] = matrix["RID"].astype(int)
    baseline_mask = matrix[visit_col] == baseline_code
    baseline_matrix = matrix.loc[baseline_mask].copy()
    n_baseline_samples = int(len(baseline_matrix))
    logger.info(
        "Baseline samples (VISCODE2 == %r) in delivery: %d",
        baseline_code,
        n_baseline_samples,
    )

    baseline_rids: set[int] = set(baseline_matrix["RID"].tolist())
    missing_in_delivery: list[int] = sorted(cohort_rids - baseline_rids)
    if missing_in_delivery:
        raise ValueError(
            "Cohort RIDs absent from the Cruchaga baseline SomaScan "
            f"delivery: {missing_in_delivery}. The cohort builder enforces "
            "`has_somascan == True` so this should be impossible — "
            "the cohort and SomaScan delivery are out of sync."
        )

    cohort_matrix = baseline_matrix.loc[baseline_matrix["RID"].isin(cohort_rids)].copy()

    rid_counts = cohort_matrix["RID"].value_counts()
    duplicated_rids = sorted(rid_counts[rid_counts > 1].index.astype(int).tolist())
    if duplicated_rids:
        raise ValueError(
            "Multiple baseline SomaScan rows for cohort RIDs: "
            f"{duplicated_rids}. Refusing to silently pick one."
        )

    expected_n = len(cohort_rids)
    if len(cohort_matrix) != expected_n:
        raise ValueError(
            "After cohort-baseline intersection, expected "
            f"{expected_n} rows (one per cohort RID) but got "
            f"{len(cohort_matrix)}."
        )

    nan_plate_mask = _is_blank(cohort_matrix["PlateId"])
    n_nan_plate = int(nan_plate_mask.sum())
    if n_nan_plate:
        bad_rids = sorted(cohort_matrix.loc[nan_plate_mask, "RID"].astype(int).tolist())
        raise ValueError(
            f"{n_nan_plate} cohort RID(s) have blank `PlateId` in the "
            f"Cruchaga delivery: {bad_rids[:10]}"
            f"{' (+more)' if len(bad_rids) > 10 else ''}. "
            "Cannot proceed with ComBat without a plate label per sample."
        )

    batch = (
        cohort_matrix.set_index("RID")
        .loc[:, ["PlateId", "EXAMDATE"]]
        .rename(columns={"PlateId": "plate_id", "EXAMDATE": "examdate"})
    )
    batch.index = batch.index.astype(int)
    batch.index.name = "RID"
    batch["plate_id"] = batch["plate_id"].astype("string").str.strip()
    batch["examdate"] = batch["examdate"].astype("string").str.strip()

    qc: dict[str, object] = {
        "matrix_path": str(matrix_path),
        "n_baseline_samples_in_delivery": n_baseline_samples,
        "cohort_n": expected_n,
        "plate_column_name_raw": "PlateId",
        "has_run_date_column": False,
        "examdate_is_assay_run_date": False,
        "additional_batch_columns_found": [],
    }
    batch.attrs["batch_metadata"] = qc

    logger.info(
        "load_batch_metadata: %d cohort RIDs, %d distinct plates",
        len(batch),
        batch["plate_id"].nunique(),
    )
    return batch


def log2_transform(X: pd.DataFrame) -> pd.DataFrame:
    """Apply a strict point-wise log2 transform to a SomaScan RFU matrix.

    First step of the preprocessing pipeline. The transform is purely
    element-wise — no statistics are computed across rows or columns — so
    it is safe to call once on the full cohort matrix before splits are
    drawn (no leakage). NaN cells are preserved verbatim because
    ``numpy.log2`` already maps ``NaN`` to ``NaN``.

    Per ADR-0004 the Cruchaga lab post-QC matrix arrives back-transformed
    to raw RFU (linear scale) with ≈ 1.93% of cells set to NaN by the
    upstream 1.5×IQR outlier replacement; both properties are inherited
    by the output of this function modulo the log2 scale change.

    Args:
        X: Raw RFU matrix indexed by ``RID`` with columns labelled by
            ``SeqId``. Shape ``(n_subjects, n_aptamers)``. Non-NaN cells
            must be strictly positive (the SomaLogic ANML normalization
            guarantees this); if any non-NaN value is ``<= 0`` the
            function raises ``ValueError`` rather than silently logging
            it.

    Returns:
        The log2-transformed matrix with identical shape, index
        (including ``index.name``), columns (including ``columns.name``)
        and NaN mask as the input.

    Raises:
        ValueError: If any non-NaN cell is ``<= 0``. SomaScan raw RFU
            is strictly positive by construction; a non-positive value
            signals upstream corruption that must be investigated, not
            clamped or floored.
    """
    values = X.to_numpy(copy=False)
    is_nan = np.isnan(values)
    nonpositive = (values <= 0) & ~is_nan
    if bool(nonpositive.any()):
        n_bad = int(nonpositive.sum())
        raise ValueError(
            f"log2_transform received {n_bad} non-positive non-NaN cell(s); "
            "SomaScan raw RFU is strictly positive by construction "
            "(ANML normalization upstream). Refusing to silently log a "
            "non-positive value — investigate the input matrix."
        )

    transformed = pd.DataFrame(
        np.log2(values),
        index=X.index.copy(),
        columns=X.columns.copy(),
    )
    transformed.index.name = X.index.name
    transformed.columns.name = X.columns.name
    return transformed


# ---------------------------------------------------------------------------
# Parametric reference-based ComBat (ADR-0013 + ADR-0014).
# In-tree implementation following Johnson, Li & Rabinovic (Biostatistics
# 2007) with the sva-style reference-batch extension. The reference batch
# is preserved exactly (γ* = 0, δ²* = 1 by construction); non-reference
# batches are EB-shrunk against parametric priors estimated from their
# own γ̂ and δ̂² across proteins.
# ---------------------------------------------------------------------------

# Convergence settings for the EB posterior iteration. The tolerances are
# relative-change ceilings (matches sva), capped at MAX_EB_ITER iterations
# to refuse to hang on a degenerate fixture.
_COMBAT_EB_TOL: float = 1e-4
_COMBAT_MAX_ITER: int = 500


@dataclass(frozen=True)
class _ComBatParams:
    """Frozen parameters produced by the ComBat fit phase.

    The dataclass is private; downstream code receives the adjusted
    matrices and (optionally) the parameter snapshot via
    ``X_train_adj.attrs['combat_params']``. The frozen ``dataclass`` makes
    the fit/transform separability explicit at the type level: once
    constructed, parameters are not mutated by ``_apply_combat_params``.

    Attributes:
        ref_batch: Reference plate identifier.
        train_batches: Ordered tuple of every batch label seen in train.
            ``gamma_star.index`` and ``delta2_star.index`` mirror this.
        alpha: Per-protein grand-mean estimate ``α̂_g`` — the mean of
            the reference batch in train. Indexed by SeqId.
        sigma: Per-protein pooled within-batch standard deviation
            ``σ̂_g``, computed across the train fold. Indexed by SeqId.
        gamma_star: Posterior batch-additive shift in Z space,
            shape ``(n_batches, G)``. Row index: plate id; column index:
            SeqId. The reference batch's row is identically zero.
        delta2_star: Posterior batch-multiplicative variance in Z space,
            shape ``(n_batches, G)``. The reference batch's row is
            identically one. Stored as δ²* (variance); the apply phase
            divides by ``sqrt(δ²*)``.
        train_medians: Per-protein median computed on the train fold
            (with NaN skipped). Used to impute NaN cells at apply time
            so ``α̂``, ``σ̂``, ``γ̂``, ``δ̂²`` can be estimated and
            applied numerically; the input NaN mask is restored on the
            output by the apply phase.
        internal_imputation: ``True`` if any input cell was NaN and the
            wrapper had to substitute the train median for parameter
            estimation. Surfaced into ``attrs`` so the audit log can
            confirm the NaN-handling path the run actually took.
        eb_iterations: Per non-reference batch, the iteration count at
            which the EB posterior converged (or ``_COMBAT_MAX_ITER`` if
            the cap was hit). Empty if no EB ran.
    """

    ref_batch: str
    train_batches: tuple[str, ...]
    alpha: pd.Series
    sigma: pd.Series
    gamma_star: pd.DataFrame
    delta2_star: pd.DataFrame
    train_medians: pd.Series
    internal_imputation: bool
    eb_iterations: dict[str, int]


def _moment_priors(
    gamma_hat_row: np.ndarray, delta2_hat_row: np.ndarray
) -> tuple[float, float, float, float] | None:
    """Method-of-moments hyperprior estimates for a single batch.

    γ̂_{ig} are assumed Normal(γ̄_i, τ̄²_i); δ̂²_{ig} are assumed
    Inverse-Gamma(λ̄_i, θ̄_i). The two priors are estimated independently
    from the across-protein sample mean and variance of γ̂ and δ̂², as
    in Johnson 2007 §2.2.

    Returns ``None`` when either prior is degenerate (zero sample
    variance), signalling that EB shrinkage should be skipped for the
    batch — the MOM-prior moments are undefined under those conditions
    and a forced update would silently divide by zero.
    """
    gamma_bar = float(np.mean(gamma_hat_row))
    tau2_bar = float(np.var(gamma_hat_row, ddof=1))
    if tau2_bar <= 0.0:
        return None
    v_bar = float(np.mean(delta2_hat_row))
    s2 = float(np.var(delta2_hat_row, ddof=1))
    if s2 <= 0.0 or v_bar <= 0.0:
        return None
    lambda_bar = (2.0 * s2 + v_bar**2) / s2
    theta_bar = (v_bar**3 + v_bar * s2) / s2
    return gamma_bar, tau2_bar, lambda_bar, theta_bar


def _eb_iterate(
    z_batch: np.ndarray,
    gamma_hat_row: np.ndarray,
    delta2_hat_row: np.ndarray,
    *,
    gamma_bar: float,
    tau2_bar: float,
    lambda_bar: float,
    theta_bar: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Parametric EB posterior iteration for one batch.

    Johnson 2007 §2.3 conditional posterior expectations:

    * γ*_{ig} = (n_i τ̄² γ̂_{ig} + δ²*_{ig} γ̄) / (n_i τ̄² + δ²*_{ig})
    * δ²*_{ig} = (θ̄ + ½ Σ_j (Z_{ijg} − γ*_{ig})²)
                 / (n_i/2 + λ̄ − 1)

    Iterated until the maximum relative change in γ* and δ²* drops below
    ``_COMBAT_EB_TOL`` or the iteration cap is hit. The relative-change
    convergence rule mirrors `sva`'s ComBat.R.

    Args:
        z_batch: Standardized residuals for this batch, shape ``(n_i, G)``.
        gamma_hat_row: Initial γ̂_{ig} (sample mean over j of Z), shape ``(G,)``.
        delta2_hat_row: Initial δ̂²_{ig} (sample variance over j), shape ``(G,)``.
        gamma_bar, tau2_bar, lambda_bar, theta_bar: MOM hyperpriors.

    Returns:
        ``(gamma_star, delta2_star, n_iter)``. ``n_iter`` is the iteration
        count at which convergence was reached, or ``_COMBAT_MAX_ITER`` on
        cap-out (in which case the caller logs a warning).
    """
    n_i = float(z_batch.shape[0])
    half_denom = n_i / 2.0 + lambda_bar - 1.0
    g_star = gamma_hat_row.copy()
    d2_star = delta2_hat_row.copy()
    for n_iter in range(1, _COMBAT_MAX_ITER + 1):
        denom_g = n_i * tau2_bar + d2_star
        g_star_new = (n_i * tau2_bar * gamma_hat_row + d2_star * gamma_bar) / denom_g
        # Sum of squared deviations from the new γ*, per protein.
        ssq = np.sum((z_batch - g_star_new) ** 2, axis=0)
        d2_star_new = (theta_bar + 0.5 * ssq) / half_denom

        # Relative-change convergence rule (sva-style).
        change_g = np.max(np.abs(g_star_new - g_star) / (np.abs(g_star) + 1e-10))
        change_d = np.max(np.abs(d2_star_new - d2_star) / (np.abs(d2_star) + 1e-10))
        g_star = g_star_new
        d2_star = d2_star_new
        if max(float(change_g), float(change_d)) < _COMBAT_EB_TOL:
            return g_star, d2_star, n_iter
    return g_star, d2_star, _COMBAT_MAX_ITER


def _fit_combat_params(
    X_train: pd.DataFrame,
    batch_train: pd.Series,
    ref_batch: str | None = None,
) -> _ComBatParams:
    """Fit parametric reference-based ComBat parameters on train only.

    The function never reads from any held-out set; it is the only place
    statistics are estimated over the protein matrix in the ComBat
    step (test-time work is `_apply_combat_params`).

    Algorithm (Johnson 2007 §2.1–§2.3, sva-style ref-batch extension):

    1. Per-protein train medians are computed once (NaN-skipping) and
       used to impute missing cells for the rest of the fit. The output
       still carries the original NaN mask (restored by the apply
       function); the imputation is local to parameter estimation.
    2. ``α̂_g = mean(X_train[ref_batch], axis=0)`` — the per-protein
       grand-mean estimate is anchored on the reference batch.
    3. ``σ̂_g²`` is the pooled within-batch variance across the train
       fold (each batch centered on its own mean, sum-of-squares divided
       by the total number of train samples). Reference batch implementation
       choice: pooled (not ref-only) for numerical stability when the
       reference plate is the largest but still ``O(10)`` samples.
    4. Z = (X_train − α̂) / σ̂ ; γ̂_ig, δ̂²_ig from sample mean and
       sample variance of Z within each batch.
    5. For each non-reference batch: estimate Normal / Inverse-Gamma
       MOM hyperpriors from the across-protein distribution of
       γ̂_{i,·} and δ̂²_{i,·}, iterate the EB posterior until
       convergence. The reference batch is excluded from EB shrinkage
       and its parameters are fixed at ``γ* = 0, δ²* = 1`` — this is
       what guarantees train subjects on the reference plate are
       returned unchanged.

    Edge cases handled explicitly:

    * Batch with ``n_i == 1``: γ̂ is the single sample's Z value, but
      δ̂² is undefined. The batch is treated like the reference (γ* = 0,
      δ²* = 1) and EB is skipped — there is no plate-specific bias to
      apply because the EB prior would collapse to the global mean.
    * Degenerate MOM prior (zero across-protein variance of γ̂ or δ̂²):
      EB is skipped and γ̂, δ̂² are used directly as γ*, δ²*. Only
      reachable in synthetic fixtures with too few proteins.
    * ``σ̂_g == 0`` for some protein: replaced by 1.0 with a logged
      warning; downstream Z values for that protein are then
      ``Y − α̂`` (no scaling). This only happens if the protein is
      constant across the entire train fold, which is impossible on
      real SomaScan data after the log2 transform.

    Args:
        X_train: Training matrix, shape ``(n_train, n_proteins)``,
            RID-indexed, columns are SeqId. May contain NaN.
        batch_train: Plate ids for training samples; index must match
            ``X_train.index``.
        ref_batch: Reference plate identifier. If ``None``, defaults to
            the largest train plate. Must exist in ``batch_train`` if
            provided.

    Returns:
        Frozen `_ComBatParams`.

    Raises:
        ValueError: If indices mismatch, if ``ref_batch`` is not present
            in ``batch_train``, or if the reference batch carries zero
            train samples.
    """
    if not X_train.index.equals(batch_train.index):
        raise ValueError(
            "X_train.index and batch_train.index must match exactly. "
            f"X_train: {X_train.index[:5].tolist()}…; "
            f"batch_train: {batch_train.index[:5].tolist()}…"
        )
    if X_train.empty:
        raise ValueError("X_train is empty; ComBat fit requires at least one sample.")

    batch_train = batch_train.astype("string")
    batch_counts = batch_train.value_counts()
    if ref_batch is None:
        # Largest-train-plate heuristic (ADR-0013 #4 / ADR-0014).
        ref_batch_resolved = str(batch_counts.idxmax())
    else:
        ref_batch_resolved = str(ref_batch)
        if ref_batch_resolved not in batch_counts.index:
            raise ValueError(
                f"ref_batch={ref_batch_resolved!r} is not present in "
                f"batch_train (observed batches: "
                f"{sorted(batch_counts.index.tolist())})."
            )
    n_ref = int(batch_counts.loc[ref_batch_resolved])
    if n_ref < 1:
        raise ValueError(
            f"Reference batch {ref_batch_resolved!r} has {n_ref} train "
            "samples; cannot anchor ComBat on an empty batch."
        )

    # 1. Train-fold per-protein medians for NaN imputation.
    train_medians = X_train.median(axis=0, skipna=True)
    if train_medians.isna().any():
        bad = train_medians.index[train_medians.isna()].tolist()
        raise ValueError(
            f"{len(bad)} protein(s) are all-NaN in X_train (e.g. {bad[:3]}). "
            "ComBat cannot estimate per-batch parameters when a protein has "
            "no observations in train."
        )
    nan_mask_train = X_train.isna()
    internal_imputation = bool(nan_mask_train.to_numpy().any())
    xi = X_train.fillna(train_medians).astype(float)

    # 2. α̂ — mean of reference batch.
    ref_mask = batch_train == ref_batch_resolved
    alpha = xi.loc[ref_mask].mean(axis=0)

    # 3. σ̂² — pooled within-batch variance across the train fold.
    n_train = int(xi.shape[0])
    sse = np.zeros(xi.shape[1], dtype=float)
    train_batches = list(batch_counts.index.astype(str))
    for b in train_batches:
        b_mask = batch_train == b
        block = xi.loc[b_mask].to_numpy()
        block_mean = block.mean(axis=0)
        sse += np.sum((block - block_mean) ** 2, axis=0)
    sigma2_pooled = sse / float(n_train)
    sigma = np.sqrt(sigma2_pooled)
    n_zero_sigma = int(np.sum(sigma <= 0.0))
    if n_zero_sigma:
        logger.warning(
            "apply_combat: %d protein(s) have zero pooled within-batch "
            "variance in train; replacing σ̂ with 1.0 for those columns. "
            "Downstream Z values for those proteins reduce to (Y − α̂).",
            n_zero_sigma,
        )
    sigma_series = pd.Series(
        np.where(sigma > 0.0, sigma, 1.0),
        index=xi.columns,
        name="sigma",
    )

    # 4. Standardize.
    z = (xi - alpha) / sigma_series

    # γ̂, δ̂² per batch.
    g_proteins = xi.columns
    gamma_hat = pd.DataFrame(
        0.0, index=pd.Index(train_batches, name="plate_id"), columns=g_proteins
    )
    delta2_hat = pd.DataFrame(
        1.0, index=pd.Index(train_batches, name="plate_id"), columns=g_proteins
    )
    n_per_batch: dict[str, int] = {}
    for b in train_batches:
        b_mask = batch_train == b
        z_b = z.loc[b_mask].to_numpy()
        n_b = int(z_b.shape[0])
        n_per_batch[b] = n_b
        gamma_hat.loc[b] = z_b.mean(axis=0)
        if n_b > 1:
            delta2_hat.loc[b] = z_b.var(axis=0, ddof=1)

    # 5. EB shrinkage for non-reference batches.
    gamma_star = gamma_hat.copy()
    delta2_star = delta2_hat.copy()
    eb_iterations: dict[str, int] = {}

    # Reference batch: identity by construction.
    gamma_star.loc[ref_batch_resolved] = 0.0
    delta2_star.loc[ref_batch_resolved] = 1.0

    for b in train_batches:
        if b == ref_batch_resolved:
            continue
        n_b = n_per_batch[b]
        if n_b < 2:
            # Cannot estimate δ̂² — treat like reference (no per-plate bias).
            gamma_star.loc[b] = 0.0
            delta2_star.loc[b] = 1.0
            logger.info(
                "apply_combat: batch %r has only %d train sample(s); "
                "skipping EB and applying identity for this batch.",
                b,
                n_b,
            )
            continue
        prior = _moment_priors(
            gamma_hat.loc[b].to_numpy(),
            delta2_hat.loc[b].to_numpy(),
        )
        if prior is None:
            # Degenerate prior: keep γ̂, δ̂² as-is, no shrinkage.
            logger.info(
                "apply_combat: batch %r has degenerate MOM prior; using "
                "γ̂ and δ̂² directly without EB shrinkage.",
                b,
            )
            continue
        gamma_bar, tau2_bar, lambda_bar, theta_bar = prior
        b_mask = batch_train == b
        z_b = z.loc[b_mask].to_numpy()
        g_star, d2_star, n_iter = _eb_iterate(
            z_b,
            gamma_hat.loc[b].to_numpy(),
            delta2_hat.loc[b].to_numpy(),
            gamma_bar=gamma_bar,
            tau2_bar=tau2_bar,
            lambda_bar=lambda_bar,
            theta_bar=theta_bar,
        )
        gamma_star.loc[b] = g_star
        delta2_star.loc[b] = d2_star
        eb_iterations[b] = n_iter
        if n_iter >= _COMBAT_MAX_ITER:
            logger.warning(
                "apply_combat: EB iteration cap (%d) reached for batch %r; "
                "posterior may not have converged.",
                _COMBAT_MAX_ITER,
                b,
            )

    return _ComBatParams(
        ref_batch=ref_batch_resolved,
        train_batches=tuple(train_batches),
        alpha=alpha.astype(float),
        sigma=sigma_series.astype(float),
        gamma_star=gamma_star.astype(float),
        delta2_star=delta2_star.astype(float),
        train_medians=train_medians.astype(float),
        internal_imputation=internal_imputation,
        eb_iterations=eb_iterations,
    )


def _apply_combat_params(
    X: pd.DataFrame,
    batch: pd.Series,
    params: _ComBatParams,
) -> pd.DataFrame:
    """Apply pre-fitted ComBat parameters to an arbitrary matched matrix.

    Used twice by :func:`apply_combat` — once to transform the train fold
    that produced ``params`` (no-op identity for the reference batch, EB
    shift for the rest) and once to transform the held-out test fold
    (same logic, plus the novel-batch policy from ADR-0013 #3 for plates
    absent from train).

    Novel-batch policy (ADR-0013 #3 + ADR-0014):

    * If a sample's batch is not in ``params.train_batches``, no
      per-plate adjustment is applied. In the reference-anchored
      parametrization, the global location shift implied by the
      reference batch is zero, so the sample passes through unchanged
      (with NaN cells restored at the end).

    NaN handling:

    * Input NaN cells are imputed with ``params.train_medians`` for the
      Z-space arithmetic. The original NaN mask of ``X`` is then
      restored bit-for-bit on the output, so the function preserves the
      input NaN pattern exactly (asserted by
      :func:`test_combat_preserves_nan_pattern`).

    Args:
        X: Matrix to adjust, same column schema as the matrix used to
            fit ``params``.
        batch: Plate ids for the rows of ``X``; index must match
            ``X.index``.
        params: Fitted parameters from :func:`_fit_combat_params`.

    Returns:
        ``X_adj`` with identical shape, index (with ``index.name``),
        columns (with ``columns.name``), dtype-float, and NaN mask as
        ``X``.

    Raises:
        ValueError: If ``X`` and ``batch`` indices disagree, or if
            ``X.columns`` does not match ``params.alpha.index``.
    """
    if not X.index.equals(batch.index):
        raise ValueError(
            "X.index and batch.index must match exactly. "
            f"X: {X.index[:5].tolist()}…; batch: {batch.index[:5].tolist()}…"
        )
    if not X.columns.equals(params.alpha.index):
        raise ValueError(
            "X.columns must match the columns of the matrix that fit `params`. "
            "Mismatch detected — refusing to silently subset or re-order."
        )

    batch = batch.astype("string")
    alpha = params.alpha.to_numpy()
    sigma = params.sigma.to_numpy()

    nan_mask = X.isna()
    xi = X.fillna(params.train_medians).astype(float).to_numpy()
    z = (xi - alpha) / sigma

    x_adj = np.empty_like(z)
    train_batch_set = set(params.train_batches)
    gamma_star_by_batch = {
        b: params.gamma_star.loc[b].to_numpy() for b in train_batch_set
    }
    delta_star_by_batch = {
        b: np.sqrt(params.delta2_star.loc[b].to_numpy()) for b in train_batch_set
    }
    batch_arr = batch.to_numpy()

    for i in range(xi.shape[0]):
        b_label = str(batch_arr[i])
        if b_label in train_batch_set:
            g_star = gamma_star_by_batch[b_label]
            d_star = delta_star_by_batch[b_label]
            x_adj[i] = sigma * (z[i] - g_star) / d_star + alpha
        else:
            # Novel batch — identity (global shift is zero under the
            # reference-anchored parametrization).
            x_adj[i] = xi[i]

    x_adj_df = pd.DataFrame(
        x_adj,
        index=X.index.copy(),
        columns=X.columns.copy(),
    )
    x_adj_df.index.name = X.index.name
    x_adj_df.columns.name = X.columns.name
    # Restore the original NaN mask element-wise.
    x_adj_df = x_adj_df.mask(nan_mask)
    return x_adj_df


def apply_combat(
    X_train: pd.DataFrame,
    batch_train: pd.Series,
    X_test: pd.DataFrame,
    batch_test: pd.Series,
    ref_batch: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply reference-based parametric ComBat (ADR-0013 + ADR-0014).

    Fit on train only; apply to test using train-derived parameters. No
    ``mod`` covariates. Reference batch defaults to the largest plate in
    ``batch_train`` if ``ref_batch`` is ``None``.

    Novel-test-plate policy (ADR-0013 decision #3): test samples whose
    plate is absent from ``batch_train`` receive no per-plate γ/δ
    adjustment. Under the reference-anchored parametrization the implied
    global shift is zero, so those samples are returned unchanged (with
    the input NaN mask restored).

    NaN preservation: the input NaN mask is restored bit-for-bit in the
    output. The implementation imputes per-train-fold (median per
    protein) for parameter estimation only — see
    :func:`_fit_combat_params` and :func:`_apply_combat_params`.

    Internal structure (private helpers): the function calls
    :func:`_fit_combat_params` once on ``(X_train, batch_train)``, then
    invokes :func:`_apply_combat_params` twice — once for train, once
    for test — with the same `_ComBatParams` snapshot. The fitted
    parameters are stashed on ``X_train_adj.attrs['combat_params']`` so
    the diagnostic script and the numerical-recovery test can inspect
    ``α̂``, ``σ̂``, ``γ*``, ``δ²*`` without re-running the fit.

    Args:
        X_train: Training matrix, shape ``(n_train, n_proteins)``,
            RID-indexed, columns are SeqId. May contain NaN.
        batch_train: Plate ids for training samples, indexed by RID
            matching ``X_train``.
        X_test: Test matrix, same column schema as ``X_train``. May be
            empty (the function then returns an empty test output of
            matching schema).
        batch_test: Plate ids for test samples.
        ref_batch: Reference plate identifier. If ``None``, defaults to
            the most frequent plate in ``batch_train``.

    Returns:
        ``(X_train_adj, X_test_adj)`` with the same shapes and NaN
        patterns as the inputs. ``X_train_adj.attrs['combat_params']``
        carries a serializable snapshot of the fitted parameters
        (``ref_batch``, ``train_batches``, ``alpha``, ``sigma``,
        ``gamma_star``, ``delta2_star``, ``internal_imputation``,
        ``eb_iterations``) for downstream audit and inspection.

    Raises:
        ValueError: If ``X_train.index`` and ``batch_train.index``
            disagree, if ``X_train.columns`` and ``X_test.columns``
            disagree, or if an explicit ``ref_batch`` is not in
            ``batch_train``.
    """
    if not X_train.columns.equals(X_test.columns):
        raise ValueError(
            "X_train and X_test must share the same column schema "
            "(SeqId order and names). Mismatch detected — refusing to "
            "silently re-order or re-index."
        )

    params = _fit_combat_params(X_train, batch_train, ref_batch=ref_batch)
    X_train_adj = _apply_combat_params(X_train, batch_train, params)
    X_test_adj = _apply_combat_params(X_test, batch_test, params)

    # Expose params for audit / inspection. The attribute name mirrors
    # the existing ``somascan_qc`` pattern on `load_somascan`'s output.
    X_train_adj.attrs["combat_params"] = {
        "ref_batch": params.ref_batch,
        "train_batches": list(params.train_batches),
        "alpha": params.alpha,
        "sigma": params.sigma,
        "gamma_star": params.gamma_star,
        "delta2_star": params.delta2_star,
        "internal_imputation": params.internal_imputation,
        "eb_iterations": dict(params.eb_iterations),
    }
    return X_train_adj, X_test_adj


# ---------------------------------------------------------------------------
# Train-fold-only per-protein median imputation (ADR-0016).
# Fit on the outer-train fold, apply to the matched outer-test fold (and the
# analogous inner-fold pair for hyperparameter tuning). Mirrors the
# `_fit_combat_params` / `_apply_combat_params` fit/apply separation pinned
# by ADR-0014 — the public pair `fit_median_imputer` / `apply_median_imputer`
# is the surface the per-fold loops consume.
# ---------------------------------------------------------------------------


def fit_median_imputer(X_train: pd.DataFrame) -> pd.Series:
    """Fit per-protein medians on a train fold for ADR-0016 imputation.

    Fit phase. Computes the per-column median of ``X_train`` with
    ``skipna=True`` and returns a ``pd.Series`` indexed by the input
    columns (SeqId in the production pipeline). The output is the only
    statistic the apply phase consumes; the train fold itself is not
    retained, which makes the leakage contract explicit at the type level
    — :func:`apply_median_imputer` cannot reach back into ``X_train``.

    Edge case (per ADR-0016 §Reproducibility):
    if any column has zero non-NaN cells in ``X_train``, its per-column
    median is undefined. Such a column falls back to the **global
    train-fold median** computed across every observed cell in
    ``X_train`` (i.e. ``np.nanmedian(X_train.values)``), and a
    ``warnings.warn`` is emitted listing the affected SeqIds. This is
    a theoretical safeguard: the Cruchaga upstream QC rules out
    all-NaN columns at the cohort level, so under the production
    splits this branch is unreachable. It exists to keep the function
    contract total (no NaN ever in the returned medians) and is
    exercised by ``test_median_imputer_all_nan_column_fallback``.

    Args:
        X_train: Train-fold protein matrix, shape
            ``(n_train, n_proteins)``. RID-indexed in production, columns
            labelled by SeqId. May contain NaN (the whole point of this
            stage). Must contain at least one observed cell overall.

    Returns:
        ``medians``: ``pd.Series`` of length ``n_proteins`` indexed by
        ``X_train.columns`` (``.name == X_train.columns.name``, so SeqId
        labelling is preserved). Always NaN-free.

    Raises:
        ValueError: If ``X_train`` is empty (``X_train.size == 0``) or
            if every cell of ``X_train`` is NaN (the global-median
            fallback itself would be undefined).
    """
    if X_train.size == 0:
        raise ValueError(
            "fit_median_imputer received an empty matrix; cannot estimate "
            "per-protein medians on zero observations."
        )

    medians = X_train.median(axis=0, skipna=True)

    all_nan_mask = medians.isna()
    if bool(all_nan_mask.any()):
        bad_columns = medians.index[all_nan_mask].tolist()
        global_median_value = float(
            np.nanmedian(X_train.to_numpy(dtype=float, copy=False))
        )
        if np.isnan(global_median_value):
            raise ValueError(
                "fit_median_imputer: every cell of X_train is NaN; the "
                "global-median fallback is undefined."
            )
        medians.loc[all_nan_mask] = global_median_value
        warnings.warn(
            (
                f"fit_median_imputer: {len(bad_columns)} column(s) have zero "
                f"observed values in the train fold and fall back to the "
                f"global train-fold median "
                f"({global_median_value:.6f}). Affected SeqId(s): "
                f"{bad_columns[:10]}"
                f"{' (+more)' if len(bad_columns) > 10 else ''}. "
                "Per ADR-0016 §Reproducibility this branch is theoretical "
                "given the Cruchaga upstream QC; if you see this on real "
                "data, investigate the train fold composition."
            ),
            stacklevel=2,
        )

    medians = medians.astype(float)
    medians.index = medians.index.copy()
    if X_train.columns.name is not None:
        medians.index.name = X_train.columns.name
    return medians


def apply_median_imputer(X: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Apply per-protein medians to fill NaN cells in ``X`` (ADR-0016).

    Apply phase. For each cell of ``X`` that is NaN, substitute
    the corresponding column's value from ``medians``. Non-NaN cells are
    returned bit-for-bit unchanged (verified by
    ``test_median_imputer_preserves_observed``). The output has the
    same shape, index, columns (including ``index.name`` /
    ``columns.name``), and dtype as the input, but with zero NaN cells
    (verified by ``test_median_imputer_no_nan_out``).

    The function is the test-time side of the fit/apply separation
    pinned by ADR-0016. It cannot reach back into the train fold — it
    only sees ``medians``, which is the single statistic
    :func:`fit_median_imputer` is allowed to estimate. Mirrors the
    ``_apply_combat_params`` contract pinned by ADR-0014.

    Args:
        X: Matrix to impute, shape ``(n_rows, n_proteins)``. Same column
            schema as the matrix that produced ``medians``. May contain
            NaN.
        medians: ``pd.Series`` of per-protein medians from
            :func:`fit_median_imputer`. Must be NaN-free and its index
            must equal ``X.columns`` exactly (no silent re-ordering or
            subsetting).

    Returns:
        ``X_imputed``: ``pd.DataFrame`` with the same shape / index /
        columns / dtype as ``X``, NaN cells replaced by their
        per-protein train-fold medians, and observed cells preserved
        bit-for-bit.

    Raises:
        ValueError: If ``medians.index`` does not match ``X.columns``,
            or if ``medians`` itself contains NaN (a malformed fit
            output that would silently leak NaN into the imputed
            matrix).
    """
    if not X.columns.equals(medians.index):
        raise ValueError(
            "apply_median_imputer: medians.index must match X.columns "
            "exactly (same labels, same order). Refusing to silently "
            "re-order or subset."
        )
    if bool(medians.isna().any()):
        bad = medians.index[medians.isna()].tolist()
        raise ValueError(
            "apply_median_imputer: `medians` contains NaN for column(s) "
            f"{bad[:10]}{' (+more)' if len(bad) > 10 else ''}; a NaN "
            "median would silently leave NaN cells in the output. "
            "Investigate the fit phase (fit_median_imputer guarantees a "
            "NaN-free output)."
        )

    X_imputed = X.fillna(medians)
    X_imputed.index = X.index.copy()
    X_imputed.columns = X.columns.copy()
    X_imputed.index.name = X.index.name
    X_imputed.columns.name = X.columns.name
    return X_imputed


# ---------------------------------------------------------------------------
# Train-fold-only per-protein z-score normalization.
# Fit on the outer-train fold (post-ComBat, post-median-imputation, zero
# NaN), apply to the matched outer-test fold (and the analogous inner-fold
# pair for hyperparameter tuning). Mirrors the `fit_median_imputer` /
# `apply_median_imputer` fit/apply separation pinned by ADR-0016 (itself
# modelled on ADR-0014's in-tree ComBat decision); the public pair
# `fit_zscore` / `apply_zscore` is the surface the per-fold loops (penalized
# Cox models, representation training) consume. Standard z-score with
# ``ddof=0`` (sklearn StandardScaler convention) — an operational step,
# requiring no new ADR.
# ---------------------------------------------------------------------------


def fit_zscore(X_train: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Fit per-protein mean and standard deviation on a train fold.

    Fit phase. Computes the per-column mean and population
    standard deviation (``ddof=0``, matching
    ``sklearn.preprocessing.StandardScaler``) of ``X_train`` and returns
    them as two ``pd.Series`` indexed by the input columns (SeqId in the
    production pipeline). These two statistics are the only state the
    apply phase consumes; the train fold itself is not retained, which
    makes the leakage contract explicit at the type level —
    :func:`apply_zscore` cannot reach back into ``X_train``.

    The input is expected to be the median-imputation output: post-ComBat,
    post-median-imputation, and therefore zero-NaN. ``ddof=0`` is the
    sklearn convention; with ``n_train ≈ 271`` the difference vs
    ``ddof=1`` is a factor ``√(n/(n-1)) ≈ 1.0019`` and is taken for
    deterministic byte-equality across implementations.

    A protein with constant values across the entire train fold yields
    ``std == 0``. Such columns are not an error here — they are flagged
    (logged by SeqId) and handled by :func:`apply_zscore`'s
    zero-variance protection, which emits a zero column rather than a
    ``0/0`` NaN. On real SomaScan data after ComBat and imputation this branch
    is unreachable (ComBat output is not constant per protein); it
    exists to keep the contract total and is exercised by
    ``test_zscore_handles_zero_variance``.

    Args:
        X_train: Train-fold protein matrix, shape
            ``(n_train, n_proteins)``. RID-indexed in production, columns
            labelled by SeqId. Expected zero-NaN (median-imputation output);
            any NaN would propagate into the returned statistics via pandas'
            default ``skipna`` and is the caller's responsibility to rule
            out by running the median imputation first.

    Returns:
        ``(means, stds)``: two ``pd.Series`` of length ``n_proteins``
        indexed by ``X_train.columns`` (``.name == X_train.columns.name``,
        so SeqId labelling is preserved). ``means = X_train.mean(axis=0)``;
        ``stds = X_train.std(axis=0, ddof=0)``.

    Raises:
        ValueError: If ``X_train`` is empty (``X_train.size == 0``).
    """
    if X_train.size == 0:
        raise ValueError(
            "fit_zscore received an empty matrix; cannot estimate per-protein "
            "mean and standard deviation on zero observations."
        )

    means = X_train.mean(axis=0)
    stds = X_train.std(axis=0, ddof=0)

    zero_var_mask = stds == 0.0
    if bool(zero_var_mask.any()):
        offending = stds.index[zero_var_mask].astype(str).tolist()
        logger.warning(
            "fit_zscore: %d protein(s) have zero variance in the train fold "
            "and will produce a ZERO column under apply_zscore (not NaN). "
            "Affected SeqId(s): %s%s. On real SomaScan data after ComBat/imputation "
            "this is unreachable; investigate the train fold composition if "
            "seen in production.",
            len(offending),
            offending[:10],
            " (+more)" if len(offending) > 10 else "",
        )

    means = means.astype(float)
    stds = stds.astype(float)
    if X_train.columns.name is not None:
        means.index.name = X_train.columns.name
        stds.index.name = X_train.columns.name
    return means, stds


def apply_zscore(X: pd.DataFrame, means: pd.Series, stds: pd.Series) -> pd.DataFrame:
    """Apply per-protein z-score normalization ``(X - means) / stds``.

    Apply phase. Standardizes every column of ``X`` by the
    train-fold ``means`` and ``stds`` produced by :func:`fit_zscore`.
    The output has the same shape, index, columns (including
    ``index.name`` / ``columns.name``), and dtype-float as the input.

    The function is the test-time side of the fit/apply separation: it
    cannot reach back into the train fold — it only sees ``means`` and
    ``stds``, the two statistics :func:`fit_zscore` is allowed to
    estimate. Applied to the train fold, it yields column means within
    ``±1e-10`` of 0 and column sds within ``±1e-10`` of 1. Applied to
    the matched test fold, the column stats MAY differ from ``(0, 1)``
    because train statistics are used — this is the anti-leakage
    behaviour required by ADR-0001, not a bug.

    Zero-variance protection: for any column whose
    ``stds`` is exactly ``0`` (a constant protein across the train
    fold), the naive ``(X - means) / 0`` would yield ``±inf`` or
    ``0/0 -> NaN``. Instead, those columns are emitted as an exact ZERO
    column, and the offending SeqId(s) are logged. This keeps the output
    NaN-free and is exercised by ``test_zscore_handles_zero_variance``.

    Args:
        X: Matrix to normalize, shape ``(n_rows, n_proteins)``. Same
            column schema as the matrix that produced ``means`` / ``stds``.
            Expected zero-NaN (median-imputation output).
        means: Per-protein means from :func:`fit_zscore`. Index must
            equal ``X.columns`` exactly (no silent re-ordering or
            subsetting).
        stds: Per-protein population standard deviations (``ddof=0``)
            from :func:`fit_zscore`. Index must equal ``X.columns``
            exactly.

    Returns:
        ``X_normalized``: ``pd.DataFrame`` with the same shape / index /
        columns / dtype as ``X``, standardized per column, with
        zero-variance columns set to an exact zero column. NaN-free
        provided ``X`` is NaN-free.

    Raises:
        ValueError: If ``means.index`` or ``stds.index`` does not match
            ``X.columns`` exactly.
    """
    if not X.columns.equals(means.index):
        raise ValueError(
            "apply_zscore: means.index must match X.columns exactly (same "
            "labels, same order). Refusing to silently re-order or subset."
        )
    if not X.columns.equals(stds.index):
        raise ValueError(
            "apply_zscore: stds.index must match X.columns exactly (same "
            "labels, same order). Refusing to silently re-order or subset."
        )

    zero_var_mask = (stds == 0.0).to_numpy()
    # Substitute 1.0 for zero stds so the division never produces inf/NaN;
    # the affected columns are overwritten with an exact zero column below.
    safe_stds = stds.mask(stds == 0.0, 1.0)

    X_normalized = (X - means) / safe_stds

    if bool(zero_var_mask.any()):
        X_normalized.iloc[:, zero_var_mask] = 0.0
        offending = stds.index[zero_var_mask].astype(str).tolist()
        logger.warning(
            "apply_zscore: %d zero-variance column(s) emitted as an exact "
            "zero column (zero-variance protection). Affected SeqId(s): "
            "%s%s.",
            len(offending),
            offending[:10],
            " (+more)" if len(offending) > 10 else "",
        )

    X_normalized.index = X.index.copy()
    X_normalized.columns = X.columns.copy()
    X_normalized.index.name = X.index.name
    X_normalized.columns.name = X.columns.name
    return X_normalized


# ---------------------------------------------------------------------------
# Train-fold-only removal of the first principal component (the dominant
# axis; Δ_bio⊥ of ADR-0017 / ADR-0025). Fit on the train fold (post-z-score),
# apply to the train fold and to the matched held-out fold with the same
# direction.
# Same fit/apply separation as ComBat, imputation and z-score: the apply
# phase only sees the fitted `PC1Fit`, never the train matrix.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PC1Fit:
    """First principal component fitted on a train fold.

    Attributes:
        center: Per-column train mean, indexed by the input columns. After the
            train z-score it is zero up to rounding.
        loadings: Unit-norm PC1 direction ``v`` over the columns. Its sign is
            fixed so that the entry with the largest absolute value is
            positive; removal does not depend on the sign.
        explained_variance_ratio: Share of the total train variance carried by
            PC1 (``s_1² / Σ s_i²`` of the centered train matrix).
    """

    center: pd.Series
    loadings: pd.Series
    explained_variance_ratio: float


def fit_remove_pc1(X_train: pd.DataFrame) -> PC1Fit:
    """Fit the first principal component of a train fold.

    The train matrix is centered on its own column means and decomposed with
    an economy SVD; ``v`` is the first right singular vector. Only
    ``X_train`` is read, so the direction cannot depend on held-out rows
    (``test_remove_pc1_uses_train_only``).

    Args:
        X_train: Train-fold matrix, shape ``(n_train, n_proteins)``, with no
            NaN (the median imputation runs first). In the fold pipeline it
            is the z-scored train fold.

    Returns:
        The fitted :class:`PC1Fit`.

    Raises:
        ValueError: If ``X_train`` has fewer than 2 rows, contains NaN or
            infinite values, or has zero variance in every column.
    """
    if X_train.shape[0] < 2:
        raise ValueError(
            "fit_remove_pc1 needs at least 2 train rows to estimate a principal "
            f"component; got {X_train.shape[0]}."
        )
    values = X_train.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(
            "fit_remove_pc1: X_train contains NaN or infinite values; impute "
            "(median imputation) before removing the first principal component."
        )
    center = values.mean(axis=0)
    centered = values - center
    total_ss = float(np.sum(centered**2))
    if total_ss <= 0.0:
        raise ValueError(
            "fit_remove_pc1: X_train has zero variance in every column; the "
            "first principal component is undefined."
        )
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    v = np.array(vt[0], dtype=np.float64)
    # Deterministic sign: the largest-magnitude loading is positive.
    if v[int(np.argmax(np.abs(v)))] < 0.0:
        v = -v
    ratio = float(singular_values[0] ** 2) / total_ss

    columns = X_train.columns.copy()
    center_series = pd.Series(center, index=columns, name="center")
    loadings = pd.Series(v, index=columns.copy(), name="pc1")
    if X_train.columns.name is not None:
        center_series.index.name = X_train.columns.name
        loadings.index.name = X_train.columns.name
    return PC1Fit(
        center=center_series,
        loadings=loadings,
        explained_variance_ratio=ratio,
    )


def apply_remove_pc1(X: pd.DataFrame, pc1: PC1Fit) -> pd.DataFrame:
    """Remove a train-fitted first principal component from ``X``.

    Each row ``x`` becomes ``x − ((x − c) · v) v``, with ``c`` and ``v`` from
    :func:`fit_remove_pc1`: the component of ``x`` along the train PC1,
    measured from the train center, is subtracted. The train center itself is
    kept, so a z-scored train fold keeps column means of zero, and every
    output row has zero score on ``v``. Column standard deviations drop below
    1 (the removed axis carried part of each protein's variance); the output
    is not re-standardized.

    Args:
        X: Matrix to transform, same column schema as the train fold that
            produced ``pc1``. Must be NaN-free.
        pc1: Fitted component from :func:`fit_remove_pc1`.

    Returns:
        A float64 frame with the same index, columns and names as ``X``.

    Raises:
        ValueError: If ``X.columns`` differs from ``pc1.loadings.index`` or
            ``X`` contains NaN or infinite values.
    """
    if not X.columns.equals(pc1.loadings.index):
        raise ValueError(
            "apply_remove_pc1: X.columns must match pc1.loadings.index exactly "
            "(same labels, same order). Refusing to silently re-order or subset."
        )
    values = X.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("apply_remove_pc1: X contains NaN or infinite values.")
    v = pc1.loadings.to_numpy(dtype=np.float64)
    scores = (values - pc1.center.to_numpy(dtype=np.float64)) @ v
    out = pd.DataFrame(
        values - np.outer(scores, v),
        index=X.index.copy(),
        columns=X.columns.copy(),
    )
    out.index.name = X.index.name
    out.columns.name = X.columns.name
    return out
