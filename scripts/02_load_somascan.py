"""Entry point: load CSF SomaScan 7K and inherit Cruchaga QC.

Reads the composition config ``configs/load_somascan.yaml`` (base + ADNI
data), delegates the loading logic to :mod:`tfm.data.preprocessing`, and
writes:

* ``data/interim/somascan_raw.parquet`` — raw RFU matrix indexed by ``RID``
  with columns labelled by ``SeqId``. Shape ``(339, 7005)``.
* ``data/interim/aptamer_meta.parquet`` — manifest restricted to the 7,005
  retained analytes, indexed by ``SeqId``.
* ``reports/logs/somascan_qc.txt`` — QC report (counts dropped
  per filter, NormGroup distribution, multi-UniProt and ungeneable counts,
  NaN-cell rate, per-NormGroup median RFU sanity floor).

Methodology notes:

* The loader inherits the Cruchaga lab post-QC matrix as-is (ADR-0004) and
  applies only the structural filter ``Organism == 'Human'`` AND
  ``Type == 'Protein'`` (ADR-0005). Multi-UniProt and ungeneable aptamers
  are intentionally retained in the matrix; their downstream pathway-mask
  treatment is the job of ``03_map_pathways.py``.
* No statistical fitting happens at this stage. The log2 transform, ComBat
  and imputation live in later stages and are fit per-fold to preserve the
  anti-leakage guarantee.
* The per-NormGroup median RFU sanity stat is computed in this script
  (outside the loader) so the loader can keep its strict no-``.median()``
  contract on protein columns. It is a descriptive summary over the full
  matrix, used only for QC inspection.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from tfm.data.preprocessing import load_somascan
from tfm.utils.io import ensure_dir, save_parquet
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

# Anchor band for the upstream IQR-outlier replacement rate (ADR-0004:
# 1.93% of cells set to NaN). Outside this band → flag for investigation.
_NAN_RATE_LOW: float = 0.015
_NAN_RATE_HIGH: float = 0.025


def _norm_group_median_rfu(
    X: pd.DataFrame, aptamer_meta: pd.DataFrame
) -> dict[str, float]:
    """Per-NormGroup median RFU across the full matrix (NaN-skipping).

    Computed outside :func:`tfm.data.preprocessing.load_somascan` so the
    loader's no-``.median()`` contract on protein columns holds verbatim.
    Descriptive sanity floor only; not used for any fit/transform step.
    """
    medians: dict[str, float] = {}
    norm_group = aptamer_meta["NormGroup"].astype("string").fillna("<missing>")
    for group, seq_ids in norm_group.groupby(norm_group):
        cols = [s for s in seq_ids.index if s in X.columns]
        if not cols:
            continue
        sub = X[cols]
        median_value = float(sub.stack(future_stack=True).median(skipna=True))
        medians[str(group)] = median_value
    return medians


def _format_norm_group_counts(counts: dict[str, int]) -> list[str]:
    return [f"  {k}: {v}" for k, v in sorted(counts.items())]


def _write_qc_log(
    X: pd.DataFrame,
    aptamer_meta: pd.DataFrame,
    log_path: Path,
) -> list[str]:
    """Persist the loading QC report. Returns the list of flag lines."""
    qc = X.attrs.get("somascan_qc", {})
    norm_group_counts: dict[str, int] = qc.get("norm_group_counts", {})  # type: ignore[assignment]
    nan_rate = float(qc.get("nan_rate", 0.0))
    n_nan = int(qc.get("n_nan_cells", 0))
    n_cells = int(qc.get("n_total_cells", 0))

    norm_group_medians = _norm_group_median_rfu(X, aptamer_meta)

    flags: list[str] = []
    if not (_NAN_RATE_LOW <= nan_rate <= _NAN_RATE_HIGH):
        flags.append(
            f"NaN rate {100.0 * nan_rate:.4f}% is outside the expected band "
            f"[{100.0 * _NAN_RATE_LOW:.2f}%, {100.0 * _NAN_RATE_HIGH:.2f}%] "
            "(ADR-0004 expectation ≈ 1.93%). Investigate before using the matrix."
        )
    if int(qc.get("n_cohort_rids_missing_from_delivery", 0)) != 0:
        flags.append(
            "Cohort RIDs missing from the Cruchaga baseline delivery — "
            "loader should have raised. Investigate."
        )

    lines = [
        "CSF SomaScan 7K loading audit",
        "==========================================",
        f"Matrix file:    {qc.get('matrix_path', '<unknown>')}",
        f"Manifest file:  {qc.get('manifest_path', '<unknown>')}",
        "",
        "Sample-side filter (cohort baseline intersection):",
        f"  Baseline samples in delivery (VISCODE2 == 'bl'): "
        f"{int(qc.get('n_baseline_samples_in_delivery', 0))} (expected ≈ 708)",
        f"  Cohort N (main cohort):                           "
        f"{int(qc.get('cohort_n', 0))}",
        f"  Cohort RIDs missing from delivery:                "
        f"{int(qc.get('n_cohort_rids_missing_from_delivery', 0))} "
        "(must be 0; loader raises otherwise)",
        f"  Final matrix shape:                               "
        f"{tuple(qc.get('matrix_shape', (0, 0)))}",
        "",
        "Analyte-side filter (ADR-0005: Human, Protein):",
        f"  Total analytes in manifest:           "
        f"{int(qc.get('n_analytes_total', 0))}",
        f"  Dropped (Organism != 'Human'):        "
        f"{int(qc.get('n_dropped_non_human', 0))}",
        f"  Dropped (Type != 'Protein'):          "
        f"{int(qc.get('n_dropped_non_protein', 0))}",
        f"  Dropped (union of the two):           "
        f"{int(qc.get('n_dropped_union', 0))} (expected = 3)",
        f"  Retained analytes:                    "
        f"{int(qc.get('n_analytes_kept', 0))} (expected = 7,005)",
        "",
        "Aptamer manifest fields (counts; NOT dropped, kept in matrix):",
        f"  Missing UniProt:           " f"{int(qc.get('n_no_uniprot', 0))}",
        f"  Missing EntrezGeneSymbol:  "
        f"{int(qc.get('n_no_entrez_gene_symbol', 0))} (expected ≈ 15)",
        f"  Multi-UniProt aptamers:    "
        f"{int(qc.get('n_multi_uniprot', 0))} (expected ≈ 78)",
        "",
        "NormGroup distribution (analytes per group):",
    ]
    lines += _format_norm_group_counts(norm_group_counts)

    lines += [
        "",
        "NaN cell count (preserved upstream IQR-outlier replacement):",
        f"  NaN cells / total cells:  {n_nan} / {n_cells}",
        f"  NaN rate:                 {100.0 * nan_rate:.4f}% "
        f"(expected ≈ 1.93%; flag if outside [1.50%, 2.50%])",
        "",
        "Per-NormGroup median RFU (NaN-skipping, descriptive sanity floor):",
    ]
    for group, value in sorted(norm_group_medians.items()):
        lines.append(f"  {group}: {value:.2f}")

    lines += ["", "Flags:"]
    if flags:
        lines += [f"  - {flag}" for flag in flags]
    else:
        lines.append("  none")

    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote SomaScan QC log to %s", log_path)
    return flags


@hydra.main(version_base=None, config_path="../configs", config_name="load_somascan")
def main(cfg: DictConfig) -> None:
    """Load the CSF SomaScan 7K matrix + manifest and persist artifacts."""
    set_all_seeds(int(cfg.seed))
    logger.info("Loading CSF SomaScan 7K with seed=%d", int(cfg.seed))

    data_cfg = cfg.data
    X, aptamer_meta = load_somascan(data_cfg)

    matrix_path = Path(str(data_cfg.outputs.somascan_raw_parquet))
    save_parquet(X, matrix_path)
    logger.info("Wrote SomaScan raw matrix to %s (shape=%s)", matrix_path, X.shape)

    meta_path = Path(str(data_cfg.outputs.aptamer_meta_parquet))
    save_parquet(aptamer_meta, meta_path)
    logger.info(
        "Wrote aptamer manifest to %s (shape=%s)", meta_path, aptamer_meta.shape
    )

    log_path = Path(str(data_cfg.outputs.somascan_qc_log))
    flags = _write_qc_log(X, aptamer_meta, log_path)

    qc = X.attrs.get("somascan_qc", {})
    print(
        f"SomaScan loading done — X={tuple(qc.get('matrix_shape', X.shape))}, "
        f"meta={aptamer_meta.shape}, "
        f"NaN rate={100.0 * float(qc.get('nan_rate', 0.0)):.4f}%, "
        f"flags={len(flags)}"
    )


if __name__ == "__main__":
    main()
