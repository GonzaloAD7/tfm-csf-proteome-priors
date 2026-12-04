"""Entry point: per-fold train-only z-score normalization.

Reads the composition config ``configs/apply_zscore.yaml`` (base + ADNI
data + CV splits), loads:

* ``data/interim/somascan_log2.parquet`` — post-log2 RFU matrix (339 × 7005).
* ``data/interim/batch_metadata.parquet`` — sample plate ids for ComBat.
* ``data/processed/cv_splits.pkl``     — the canonical nested CV
  structure (5 outer × 3 inner, stratified by ``event × APOE4_carrier``).

For each outer fold, the script reproduces the per-fold preprocessing chain
in its fixed order (ADR-0014 → ADR-0016 → z-score) and then fits/applies
the z-score:

1. Extracts ``train_rids`` ∪ ``val_rids`` as the outer-train fold and the
   matched ``test_rids`` as the outer-test fold (split structure).
2. ``apply_combat`` → per-fold post-ComBat matrices (NaN mask preserved
   bit-for-bit, ADR-0014).
3. ``fit_median_imputer`` / ``apply_median_imputer`` → dense, zero-NaN
   matrices (ADR-0016). The order imputation → z-score is fixed: z-score
   over NaN propagates NaN, so imputation must precede normalization.
4. ``fit_zscore`` on the imputed train fold, ``apply_zscore`` to both
   the train and the matched test fold.
5. Collects per-fold pre-normalization mean/sd ranges and verifies the
   train-fold post-normalization column means ∈ [-1e-10, 1e-10] and sds
   ∈ [1 - 1e-10, 1 + 1e-10].

The aggregated audit log at ``reports/logs/zscore_audit.txt`` carries the
per-fold table plus the post-normalization verification. The verification
is also asserted at runtime so a bad fold cannot land in the log
unnoticed.

No per-fold parquet is persisted: the ``(means, stds)`` are deterministic
given the splits + post-ComBat + post-imputation matrix, so downstream
steps re-fit on demand inside their own fold loops. This matches the
"no-global-artifact" pattern pinned by ADR-0014 (ComBat) and ADR-0016
(median imputation).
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
    apply_zscore,
    fit_median_imputer,
    fit_zscore,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


# Pre-flight invariants. ADR-0009 pins N=339; ADR-0004/0005 pin 7,005
# retained analytes; configs/base.yaml `splits.n_outer` pins the 5 outer
# folds. The post-normalization tolerance is ±1e-10.
_EXPECTED_LOG2_SHAPE: tuple[int, int] = (339, 7005)
_BATCH_COLUMN: str = "plate_id"
_EXPECTED_OUTER_FOLDS: int = 5
_POSTNORM_TOL: float = 1e-10


def _outer_train_rids(fold: dict) -> list[int]:
    """Return the union of ``train_rids`` and ``val_rids`` for an outer fold.

    The split structure puts the inner-validation RIDs in a
    separate ``val_rids`` list to make the inner-CV machinery cheaper to
    consume; both lists together are the *outer-train* fold from the
    perspective of ComBat, imputation and z-score, which only need the
    train/test outer dichotomy.
    """
    return list(fold["train_rids"]) + list(fold["val_rids"])


def _series_range(series: pd.Series) -> tuple[float, float, float]:
    """Return ``(min, mean, max)`` of a numeric Series as plain floats."""
    arr = series.to_numpy(dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    return float(arr.min()), float(arr.mean()), float(arr.max())


def _format_audit_log(
    *,
    seed: int,
    input_paths: dict[str, Path],
    input_shapes: dict[str, tuple[int, int]],
    per_fold_rows: list[dict[str, object]],
    zero_var_proteins_per_fold: list[list[str]],
) -> str:
    """Render the human-readable z-score audit log."""
    lines: list[str] = [
        "Train-fold-only per-protein z-score normalization audit",
        "===================================================================",
        "",
        "Methodology:",
        "  Per-protein z-score (standard, ddof=0; sklearn StandardScaler",
        "  convention), fit on each outer-train fold and applied to the",
        "  matched outer-test fold (and inner-fold pairs at hyperparameter-",
        "  tuning time). Operational step — no new ADR.",
        "  Fixed order ComBat (ADR-0014) → median imputation",
        "  (ADR-0016) → z-score: the normalizer consumes the dense,",
        "  zero-NaN imputed output.",
        "",
        f"Seed (for defensive `set_all_seeds` only; (means, stds) are "
        f"deterministic): {seed}",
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
        "Per-outer-fold normalization table:",
        "  pre-norm = stats of the per-column train mean / sd BEFORE z-score;",
        "  post-norm = max |column mean| and max |column sd - 1| AFTER z-score",
        "  on the train fold (required: both within ±1e-10).",
        "",
    ]
    header = (
        f"{'fold':>4}{'n_train':>9}{'n_test':>8}{'zero_var':>9}"
        f"{'preMean(min/mean/max)':>32}"
        f"{'preSd(min/mean/max)':>32}"
        f"{'post|mean|max':>15}{'post|sd-1|max':>15}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for row in per_fold_rows:
        lines.append(
            f"{int(row['fold']):>4}"
            f"{int(row['n_train']):>9}"
            f"{int(row['n_test']):>8}"
            f"{int(row['n_zero_var']):>9}"
            f"{str(row['pre_mean']):>32}"
            f"{str(row['pre_sd']):>32}"
            f"{float(row['post_mean_absmax']):>15.2e}"
            f"{float(row['post_sd_absmax']):>15.2e}"
        )

    lines += [
        "",
        f"Post-normalization train-fold check (tolerance ±{_POSTNORM_TOL:.0e}):",
    ]
    for row in per_fold_rows:
        ok = (
            float(row["post_mean_absmax"]) <= _POSTNORM_TOL
            and float(row["post_sd_absmax"]) <= _POSTNORM_TOL
        )
        lines.append(
            f"  fold {int(row['fold'])}: "
            f"max|mean|={float(row['post_mean_absmax']):.2e}, "
            f"max|sd-1|={float(row['post_sd_absmax']):.2e} — "
            + ("PASS" if ok else "FAIL")
        )

    lines += [
        "",
        "Zero-variance proteins in train per fold "
        "(expected 0; SeqId list otherwise):",
    ]
    for fold_idx, bad in enumerate(zero_var_proteins_per_fold):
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
        "  - `fit_zscore` consumes only the outer-train rows; `apply_zscore`",
        "    consumes only the resulting (means, stds) and the target matrix.",
        "    The contract is gated by test_zscore_no_leakage (mirrors",
        "    test_combat_no_leakage / test_median_imputer_no_leakage).",
        "  - Test-fold post-normalization column stats may differ from (0, 1)",
        "    because train (means, stds) are used — this is the required",
        "    anti-leakage behaviour, not a bug.",
        "  - No per-fold parquet artifact is persisted; (means, stds) are",
        "    deterministic given the byte-reproducible splits "
        "(tests/test_splits.py),",
        "    the deterministic post-ComBat matrix (ADR-0014), and the",
        "    deterministic per-fold medians (ADR-0016).",
    ]
    return "\n".join(lines) + "\n"


@hydra.main(version_base=None, config_path="../configs", config_name="apply_zscore")
def main(cfg: DictConfig) -> None:
    """Run the per-fold z-score diagnostic across the 5 outer folds."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    logger.info("Per-fold z-score normalization diagnostic (seed=%d)", seed)

    data_cfg = cfg.data
    log2_path = Path(str(data_cfg.outputs.somascan_log2_parquet))
    batch_path = Path(str(data_cfg.outputs.batch_metadata_parquet))
    splits_path = Path(str(data_cfg.outputs.cv_splits_pkl))
    audit_path = Path(str(cfg.zscore.audit_log))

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
            f"z-score pre-flight: somascan_log2.parquet shape {X.shape} "
            f"!= expected {_EXPECTED_LOG2_SHAPE} (ADR-0009 N=339, "
            "ADR-0005 7,005 analytes). Upstream drift — investigate."
        )
    if _BATCH_COLUMN not in batch.columns:
        raise ValueError(
            f"batch_metadata.parquet is missing the {_BATCH_COLUMN!r} column."
        )
    if len(splits) != _EXPECTED_OUTER_FOLDS:
        raise ValueError(
            f"z-score pre-flight: cv_splits.pkl contains {len(splits)} outer "
            f"folds; expected {_EXPECTED_OUTER_FOLDS} per "
            "configs/base.yaml `splits.n_outer`."
        )

    plate = batch[_BATCH_COLUMN].astype("string")
    plate.index = batch.index.astype(int)
    plate.index.name = "RID"

    per_fold_rows: list[dict[str, object]] = []
    zero_var_proteins_per_fold: list[list[str]] = []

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

        # ComBat → median imputation → dense input.
        X_train_adj, X_test_adj = apply_combat(
            X_train_raw, batch_train, X_test_raw, batch_test, ref_batch=None
        )
        medians = fit_median_imputer(X_train_adj)
        X_train_imp = apply_median_imputer(X_train_adj, medians)
        X_test_imp = apply_median_imputer(X_test_adj, medians)

        if bool(X_train_imp.isna().to_numpy().any()) or bool(
            X_test_imp.isna().to_numpy().any()
        ):
            raise ValueError(
                f"Fold {fold_idx}: imputed matrices still carry NaN; z-score "
                "would propagate NaN. Imputation invariant violated."
            )

        # z-score — fit on train, apply to train and test.
        means, stds = fit_zscore(X_train_imp)
        X_train_norm = apply_zscore(X_train_imp, means, stds)
        X_test_norm = apply_zscore(X_test_imp, means, stds)

        zero_var_mask = stds == 0.0
        zero_var_cols = stds.index[zero_var_mask].astype(str).tolist()
        zero_var_proteins_per_fold.append(zero_var_cols)

        # Post-normalization verification on the non-degenerate columns
        # (a zero-variance column is intentionally a zero column, sd 0).
        non_degenerate = (~zero_var_mask).to_numpy()
        post_means = X_train_norm.mean(axis=0).to_numpy()[non_degenerate]
        post_sds = X_train_norm.std(axis=0, ddof=0).to_numpy()[non_degenerate]
        post_mean_absmax = float(np.max(np.abs(post_means))) if post_means.size else 0.0
        post_sd_absmax = float(np.max(np.abs(post_sds - 1.0))) if post_sds.size else 0.0

        # Invariants — assert at runtime so a bad fold cannot land in
        # the log unnoticed.
        if X_train_norm.shape != X_train_imp.shape:
            raise ValueError(
                f"Fold {fold_idx}: train shape changed from "
                f"{X_train_imp.shape} to {X_train_norm.shape}."
            )
        if X_test_norm.shape != X_test_imp.shape:
            raise ValueError(
                f"Fold {fold_idx}: test shape changed from "
                f"{X_test_imp.shape} to {X_test_norm.shape}."
            )
        if bool(X_train_norm.isna().to_numpy().any()) or bool(
            X_test_norm.isna().to_numpy().any()
        ):
            raise ValueError(
                f"Fold {fold_idx}: z-score output introduced NaN. Violates "
                "the z-score contract (zero-variance protection should emit zero "
                "columns, not NaN)."
            )
        if post_mean_absmax > _POSTNORM_TOL or post_sd_absmax > _POSTNORM_TOL:
            raise ValueError(
                f"Fold {fold_idx}: train post-normalization stats outside the "
                f"±{_POSTNORM_TOL:.0e} band — max|mean|={post_mean_absmax:.2e}, "
                f"max|sd-1|={post_sd_absmax:.2e}."
            )

        pre_mean = _series_range(means)
        pre_sd = _series_range(stds)
        per_fold_rows.append(
            {
                "fold": fold_idx,
                "n_train": int(X_train_imp.shape[0]),
                "n_test": int(X_test_imp.shape[0]),
                "n_zero_var": len(zero_var_cols),
                "pre_mean": (
                    f"({pre_mean[0]:.3f}/{pre_mean[1]:.3f}/{pre_mean[2]:.3f})"
                ),
                "pre_sd": f"({pre_sd[0]:.3f}/{pre_sd[1]:.3f}/{pre_sd[2]:.3f})",
                "post_mean_absmax": post_mean_absmax,
                "post_sd_absmax": post_sd_absmax,
            }
        )
        logger.info(
            "Fold %d done — zero_var=%d, max|mean|=%.2e, max|sd-1|=%.2e",
            fold_idx,
            len(zero_var_cols),
            post_mean_absmax,
            post_sd_absmax,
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
            per_fold_rows=per_fold_rows,
            zero_var_proteins_per_fold=zero_var_proteins_per_fold,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote z-score audit log to %s", audit_path)

    print(
        f"z-score diagnostic done — {len(per_fold_rows)} outer folds processed; "
        "all train folds within the ±1e-10 post-normalization band; "
        f"audit log at {audit_path}."
    )


if __name__ == "__main__":
    main()
