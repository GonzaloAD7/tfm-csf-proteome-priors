"""Entry point: per-fold train-only median imputation (ADR-0016).

Reads the composition config ``configs/apply_imputation.yaml`` (base +
ADNI data + CV splits), loads:

* ``data/interim/somascan_log2.parquet`` — post-log2 RFU matrix (339 × 7005).
* ``data/interim/batch_metadata.parquet`` — sample plate ids for ComBat.
* ``data/processed/cv_splits.pkl``     — the canonical nested CV
  structure (5 outer × 3 inner, stratified by ``event × APOE4_carrier``).

For each outer fold, the script:

1. Extracts ``train_rids`` ∪ ``val_rids`` as the outer-train fold (the
   inner-val rows are still on the train side of the outer split in the
   split structure; the inner loop pulls them out separately) and the matched
   ``test_rids`` as the outer-test fold.
2. Applies ``apply_combat`` to obtain the per-fold post-ComBat matrices
   ``(X_train_adj, X_test_adj)``, with the input NaN mask preserved
   bit-for-bit per ADR-0014.
3. Fits ``fit_median_imputer`` on ``X_train_adj`` and applies it to
   both ``X_train_adj`` and ``X_test_adj``.
4. Collects per-fold counts and per-protein imputed-count distributions.

The aggregated audit log at ``reports/logs/imputation_audit.txt`` carries
the per-fold table plus the global sanity check that the sum of
test-fold imputed-cell counts across the 5 outer folds equals exactly
**55,252** — the cohort NaN total (2.33% of 339 × 7,005). A divergence
indicates a split-coverage or NaN-mask preservation bug and blocks
the stage. The check is also asserted at runtime so a bad value cannot
land in the log unnoticed.

No per-fold parquet is persisted: the medians are deterministic given
the splits + post-ComBat matrix, so downstream steps re-fit on demand
inside their own fold loops. This matches the "no-global-artifact"
pattern pinned by ADR-0014 for ComBat outputs.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.preprocessing import (
    apply_combat,
    apply_median_imputer,
    fit_median_imputer,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


# Pre-flight invariants. ADR-0009 pins N=339;
# ADR-0004/0005 pin 7,005 retained analytes; ADR-0004 §Consequences pins
# the 1.93% NaN inheritance, whose realization on this matrix is 55,252
# cells (2.33%, consistent with the ADR-0004 1.5%-2.5% band asserted by
# `test_no_imputation_applied`).
_EXPECTED_LOG2_SHAPE: tuple[int, int] = (339, 7005)
_EXPECTED_TOTAL_NAN: int = 55_252
_BATCH_COLUMN: str = "plate_id"
_EXPECTED_OUTER_FOLDS: int = 5


def _outer_train_rids(fold: dict) -> list[int]:
    """Return the union of ``train_rids`` and ``val_rids`` for an outer fold.

    The split structure puts the inner-validation RIDs in a
    separate ``val_rids`` list to make the inner-CV machinery cheaper to
    consume; both lists together are the *outer-train* fold from the
    perspective of ComBat and of the imputation, which
    only need the train/test outer dichotomy.
    """
    return list(fold["train_rids"]) + list(fold["val_rids"])


def _per_protein_imputed_distribution(nan_mask: pd.DataFrame) -> tuple[int, int, int]:
    """Return ``(min, median, max)`` per-protein imputed-cell counts."""
    per_protein = nan_mask.sum(axis=0).to_numpy()
    if per_protein.size == 0:
        return 0, 0, 0
    return (
        int(per_protein.min()),
        int(np.median(per_protein)),
        int(per_protein.max()),
    )


def _format_audit_log(
    *,
    seed: int,
    input_paths: dict[str, Path],
    input_shapes: dict[str, tuple[int, int]],
    global_nan_total: int,
    per_fold_rows: list[dict[str, object]],
    sanity_total: int,
    zero_obs_proteins_per_fold: list[list[str]],
) -> str:
    """Render the human-readable imputation audit log."""
    lines: list[str] = [
        "Train-fold-only per-protein median imputation audit",
        "================================================================",
        "",
        "Methodology:",
        "  Per-protein median imputation, fit on each outer-train fold and",
        "  applied to the matched outer-test fold (and inner-fold pairs at",
        "  hyperparameter-tuning time). Fixed by ADR-0016; mirrors the",
        "  fit/apply separation pinned by ADR-0014 for ComBat.",
        "",
        f"Seed (for defensive `set_all_seeds` only; medians are deterministic): {seed}",
        "",
        "Input artifacts:",
    ]
    for name, path in input_paths.items():
        size = path.stat().st_size if path.exists() else -1
        shape = input_shapes.get(name)
        shape_repr = f", shape {shape}" if shape is not None else ""
        lines.append(f"  - {name}: {path} ({size:,} bytes{shape_repr})")

    lines += [
        "",
        f"Cohort-wide NaN cell count (pre-ComBat, pre-imputation): "
        f"{global_nan_total:,}",
        f"  Expected per ADR-0016 §Context: {_EXPECTED_TOTAL_NAN:,}",
        "  Status: "
        + ("MATCH" if global_nan_total == _EXPECTED_TOTAL_NAN else "DRIFT"),
        "",
        "Per-outer-fold imputation table:",
        "",
    ]
    header = (
        f"{'fold':>4}{'n_train':>9}{'n_test':>8}"
        f"{'nan_train':>11}{'nan_test':>10}{'frac_train':>12}{'frac_test':>11}"
        f"{'per_protein(min/med/max)_train':>34}"
        f"{'per_protein(min/med/max)_test':>33}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for row in per_fold_rows:
        lines.append(
            f"{int(row['fold']):>4}"
            f"{int(row['n_train']):>9}"
            f"{int(row['n_test']):>8}"
            f"{int(row['nan_train']):>11}"
            f"{int(row['nan_test']):>10}"
            f"{float(row['frac_train']):>12.5f}"
            f"{float(row['frac_test']):>11.5f}"
            f"{str(row['dist_train']):>34}"
            f"{str(row['dist_test']):>33}"
        )

    lines += [
        "",
        f"Sum of NaN cells imputed across all 5 outer test folds: {sanity_total:,}",
        f"  Expected (== global NaN total): {_EXPECTED_TOTAL_NAN:,}",
        "  Status: "
        + (
            "MATCH — the split coverage guarantee holds; every NaN cell "
            "appears in exactly one outer test fold."
            if sanity_total == _EXPECTED_TOTAL_NAN
            else "DRIFT — possible split coverage bug or ComBat NaN-mask leak; "
            "investigate before proceeding."
        ),
        "",
        "All-NaN-in-train columns per fold (expected 0; SeqId list otherwise):",
    ]
    for fold_idx, bad in enumerate(zero_obs_proteins_per_fold):
        if not bad:
            lines.append(f"  fold {fold_idx}: 0 protein(s)")
        else:
            preview = ", ".join(bad[:10])
            suffix = f" (+{len(bad) - 10} more)" if len(bad) > 10 else ""
            lines.append(
                f"  fold {fold_idx}: {len(bad)} protein(s) — {preview}{suffix}"
            )

    lines += [
        "",
        "Anti-leakage contract:",
        "  - `fit_median_imputer` consumes only the outer-train rows;",
        "    `apply_median_imputer` consumes only the resulting medians and",
        "    the target matrix. The contract is gated by",
        "    test_median_imputer_no_leakage (mirrors test_combat_no_leakage).",
        "  - No per-fold parquet artifact is persisted; medians are",
        "    deterministic given the byte-reproducible splits "
        "(tests/test_splits.py) and the deterministic post-ComBat matrix "
        "(ADR-0014).",
    ]
    return "\n".join(lines) + "\n"


@hydra.main(version_base=None, config_path="../configs", config_name="apply_imputation")
def main(cfg: DictConfig) -> None:
    """Run the per-fold imputation diagnostic across the 5 outer folds."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    logger.info("Per-fold median imputation diagnostic (seed=%d)", seed)

    data_cfg = cfg.data
    log2_path = Path(str(data_cfg.outputs.somascan_log2_parquet))
    batch_path = Path(str(data_cfg.outputs.batch_metadata_parquet))
    splits_path = Path(str(data_cfg.outputs.cv_splits_pkl))
    audit_path = Path(str(cfg.imputation.audit_log))

    logger.info("Reading inputs:")
    logger.info("  somascan_log2: %s", log2_path)
    logger.info("  batch_metadata: %s", batch_path)
    logger.info("  cv_splits:     %s", splits_path)

    X = pd.read_parquet(log2_path)
    batch = pd.read_parquet(batch_path)
    with splits_path.open("rb") as fh:
        splits = pickle.load(fh)

    if X.shape != _EXPECTED_LOG2_SHAPE:
        raise ValueError(
            f"Imputation pre-flight: somascan_log2.parquet shape {X.shape} "
            f"!= expected {_EXPECTED_LOG2_SHAPE} (ADR-0009 N=339, "
            "ADR-0005 7,005 analytes). Upstream drift — investigate."
        )
    if _BATCH_COLUMN not in batch.columns:
        raise ValueError(
            f"batch_metadata.parquet is missing the {_BATCH_COLUMN!r} column."
        )
    if len(splits) != _EXPECTED_OUTER_FOLDS:
        raise ValueError(
            f"Imputation pre-flight: cv_splits.pkl contains {len(splits)} outer "
            f"folds; expected {_EXPECTED_OUTER_FOLDS} per "
            "configs/base.yaml `splits.n_outer`."
        )

    plate = batch[_BATCH_COLUMN].astype("string")
    plate.index = batch.index.astype(int)
    plate.index.name = "RID"

    global_nan_total = int(X.isna().to_numpy().sum())
    logger.info(
        "Cohort-wide NaN cells: %d (expected per ADR-0016 §Context: %d)",
        global_nan_total,
        _EXPECTED_TOTAL_NAN,
    )

    per_fold_rows: list[dict[str, object]] = []
    zero_obs_proteins_per_fold: list[list[str]] = []
    sanity_total = 0

    for fold in splits:
        fold_idx = int(fold["outer_fold"])
        train_rids = _outer_train_rids(fold)
        test_rids = list(fold["test_rids"])
        logger.info(
            "Fold %d — n_train=%d, n_test=%d",
            fold_idx,
            len(train_rids),
            len(test_rids),
        )

        X_train_raw = X.loc[train_rids]
        X_test_raw = X.loc[test_rids]
        batch_train = plate.loc[train_rids]
        batch_test = plate.loc[test_rids]

        X_train_adj, X_test_adj = apply_combat(
            X_train_raw, batch_train, X_test_raw, batch_test, ref_batch=None
        )

        # NaN counts arrive from the post-ComBat matrices (ADR-0014 preserves
        # the input mask bit-for-bit, so these equal the pre-ComBat counts).
        nan_train_mask = X_train_adj.isna()
        nan_test_mask = X_test_adj.isna()
        nan_train = int(nan_train_mask.to_numpy().sum())
        nan_test = int(nan_test_mask.to_numpy().sum())

        medians = fit_median_imputer(X_train_adj)
        # Track whether the fallback was hit on this fold by re-deriving the
        # all-NaN-in-train column set (the warning is a one-line side-effect;
        # the structural detection is independent and audit-log-bound).
        skipna_medians = X_train_adj.median(axis=0, skipna=True)
        bad_cols = skipna_medians.index[skipna_medians.isna()].astype(str).tolist()
        zero_obs_proteins_per_fold.append(bad_cols)

        X_train_imp = apply_median_imputer(X_train_adj, medians)
        X_test_imp = apply_median_imputer(X_test_adj, medians)

        # Invariants — assert at runtime so a bad fold cannot land in
        # the log unnoticed.
        if bool(X_train_imp.isna().to_numpy().any()):
            raise ValueError(
                f"Fold {fold_idx}: train-fold output still carries NaN after "
                "imputation (ADR-0016 requires none)."
            )
        if bool(X_test_imp.isna().to_numpy().any()):
            raise ValueError(
                f"Fold {fold_idx}: test-fold output still carries NaN after "
                "imputation (ADR-0016 requires none)."
            )
        if X_train_imp.shape != X_train_adj.shape:
            raise ValueError(
                f"Fold {fold_idx}: train shape changed from "
                f"{X_train_adj.shape} to {X_train_imp.shape}."
            )
        if X_test_imp.shape != X_test_adj.shape:
            raise ValueError(
                f"Fold {fold_idx}: test shape changed from "
                f"{X_test_adj.shape} to {X_test_imp.shape}."
            )

        n_total_train = int(X_train_adj.size)
        n_total_test = int(X_test_adj.size)
        frac_train = nan_train / n_total_train if n_total_train else 0.0
        frac_test = nan_test / n_total_test if n_total_test else 0.0
        dist_train = _per_protein_imputed_distribution(nan_train_mask)
        dist_test = _per_protein_imputed_distribution(nan_test_mask)

        per_fold_rows.append(
            {
                "fold": fold_idx,
                "n_train": int(X_train_adj.shape[0]),
                "n_test": int(X_test_adj.shape[0]),
                "nan_train": nan_train,
                "nan_test": nan_test,
                "frac_train": frac_train,
                "frac_test": frac_test,
                "dist_train": (f"({dist_train[0]}/{dist_train[1]}/{dist_train[2]})"),
                "dist_test": (f"({dist_test[0]}/{dist_test[1]}/{dist_test[2]})"),
            }
        )

        sanity_total += nan_test
        logger.info(
            "Fold %d done — nan_train=%d, nan_test=%d (cum. test NaN=%d)",
            fold_idx,
            nan_train,
            nan_test,
            sanity_total,
        )

    # Global sanity: every NaN cell appears in exactly one outer test fold
    # by the split coverage guarantee. Block the stage if drift.
    if sanity_total != _EXPECTED_TOTAL_NAN:
        raise ValueError(
            f"Imputation coverage sanity check failed: sum of NaN cells "
            f"imputed across the {_EXPECTED_OUTER_FOLDS} outer test folds "
            f"= {sanity_total:,}; expected {_EXPECTED_TOTAL_NAN:,} "
            "(cohort NaN total, per ADR-0016 §Context and ADR-0004). "
            "Investigate the split coverage or ComBat NaN-mask preservation "
            "(ADR-0014) before proceeding."
        )
    logger.info(
        "Global sanity check PASSED: %d NaN cells imputed across the 5 "
        "outer test folds (= cohort NaN total).",
        sanity_total,
    )

    ensure_dir(audit_path.parent)
    audit_path.write_text(
        _format_audit_log(
            seed=seed,
            input_paths={
                "somascan_log2": log2_path,
                "batch_metadata": batch_path,
                "cv_splits": splits_path,
            },
            input_shapes={
                "somascan_log2": X.shape,
                "batch_metadata": batch.shape,
            },
            global_nan_total=global_nan_total,
            per_fold_rows=per_fold_rows,
            sanity_total=sanity_total,
            zero_obs_proteins_per_fold=zero_obs_proteins_per_fold,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote imputation audit log to %s", audit_path)

    print(
        f"Imputation diagnostic done — {len(per_fold_rows)} outer folds processed; "
        f"global NaN={global_nan_total:,}; sum imputed across test folds="
        f"{sanity_total:,} (expected {_EXPECTED_TOTAL_NAN:,})."
    )


if __name__ == "__main__":
    main()
