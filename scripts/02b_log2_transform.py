"""Entry point: log2-transform the SomaScan RFU matrix.

Reads the composition config ``configs/log2_transform.yaml`` (base + ADNI
data), loads ``data/interim/somascan_raw.parquet`` (``02_load_somascan.py``),
delegates the point-wise transform to
:func:`tfm.data.preprocessing.log2_transform`, and writes:

* ``data/interim/somascan_log2.parquet`` — log2-transformed RFU matrix
  indexed by ``RID`` with columns labelled by ``SeqId``. Shape preserved
  at ``(339, 7005)``; NaN mask preserved verbatim.
* ``reports/figures/stage2_log2_medians.pdf`` — histogram of per-protein
  medians (one value per aptamer, 7,005 bars total) with a shaded
  sane-range band ``[5, 15]`` on log2 scale for visual inspection.
* ``reports/logs/somascan_log2.txt`` — audit summary: input /
  output shapes, NaN counts and rates (must match exactly), summary
  stats of per-protein medians, and the percentage of medians inside
  ``[5, 15]``.

Methodology notes:

* Per ADR-0004 we do NOT apply a CV filter on top of the Cruchaga lab
  QC, and we do NOT add an outlier detection pass.
* Imputation of the upstream IQR-outlier NaNs is the job of a later step
  (ADR-0016) and is fit on the train fold only.
* The driver pre-flights the input parquet against ADR-0009 (cohort
  N = 339) and ADR-0004 (NaN rate ≈ 1.93% on the ADNI subset, observed
  ≈ 2.33%; band [1.5%, 2.5%]) to catch upstream drift loudly before
  spending compute on the transform.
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

from tfm.data.preprocessing import log2_transform  # noqa: E402
from tfm.utils.io import ensure_dir, save_parquet  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

# Pre-flight invariants on the input parquet (``somascan_raw.parquet``).
_EXPECTED_SHAPE: tuple[int, int] = (339, 7005)
_NAN_RATE_LOW: float = 0.015
_NAN_RATE_HIGH: float = 0.025

# Sane log2-scale band for per-protein medians (ADR-0004).
_LOG2_MEDIAN_BAND_LOW: float = 5.0
_LOG2_MEDIAN_BAND_HIGH: float = 15.0


def _preflight(raw: pd.DataFrame) -> tuple[int, float]:
    """Assert shape and NaN-rate invariants on the raw SomaScan input.

    Returns the input NaN count and NaN rate so they can be cross-checked
    against the post-transform values in the audit log.
    """
    if raw.shape != _EXPECTED_SHAPE:
        raise ValueError(
            f"log2 pre-flight: somascan_raw.parquet shape {raw.shape} "
            f"!= expected {_EXPECTED_SHAPE} (ADR-0009 cohort N=339, "
            "ADR-0005 analyte count 7,005). Upstream drift — investigate "
            "the SomaScan loading before re-running."
        )
    n_nan = int(raw.isna().to_numpy().sum())
    n_cells = int(raw.shape[0]) * int(raw.shape[1])
    nan_rate = float(n_nan) / float(n_cells)
    if not (_NAN_RATE_LOW <= nan_rate <= _NAN_RATE_HIGH):
        raise ValueError(
            f"log2 pre-flight: NaN rate {100.0 * nan_rate:.4f}% is "
            f"outside the expected band [{100.0 * _NAN_RATE_LOW:.2f}%, "
            f"{100.0 * _NAN_RATE_HIGH:.2f}%] (ADR-0004 expectation ≈ 1.93% "
            "global, ≈ 2.33% on the ADNI subset). Upstream drift — "
            "investigate the SomaScan loading before re-running."
        )
    return n_nan, nan_rate


def _per_protein_medians(transformed: pd.DataFrame) -> np.ndarray:
    """Per-protein medians on the log2 matrix, computed in the driver.

    Kept out of :func:`log2_transform` so the function's strict
    no-statistics contract holds verbatim. Used only for the audit
    figure and log; never fed back into any pipeline step.
    """
    medians = transformed.median(axis=0, skipna=True).to_numpy()
    return np.asarray(medians, dtype=float)


def _save_medians_figure(medians: np.ndarray, figure_path: Path) -> None:
    """Histogram of per-protein medians with the [5, 15] sane band shaded."""
    ensure_dir(figure_path.parent)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(medians, bins=80, color="#3a6ea5", edgecolor="white", linewidth=0.4)
    ax.axvspan(
        _LOG2_MEDIAN_BAND_LOW,
        _LOG2_MEDIAN_BAND_HIGH,
        color="#fcd34d",
        alpha=0.25,
        label=f"Sane band [{_LOG2_MEDIAN_BAND_LOW:.0f}, "
        f"{_LOG2_MEDIAN_BAND_HIGH:.0f}]",
    )
    ax.set_xlabel("Per-protein median (log2 RFU)")
    ax.set_ylabel("Number of aptamers")
    ax.set_title("Distribution of per-protein medians after log2 transform")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, format="pdf")
    plt.close(fig)
    logger.info("Wrote log2-medians histogram to %s", figure_path)


def _write_log(
    raw: pd.DataFrame,
    transformed: pd.DataFrame,
    n_nan_in: int,
    nan_rate_in: float,
    medians: np.ndarray,
    log_path: Path,
) -> None:
    """Persist the log2-transform audit summary."""
    n_nan_out = int(transformed.isna().to_numpy().sum())
    n_cells_out = int(transformed.shape[0]) * int(transformed.shape[1])
    nan_rate_out = float(n_nan_out) / float(n_cells_out) if n_cells_out else 0.0

    medians_min = float(np.nanmin(medians))
    medians_max = float(np.nanmax(medians))
    medians_median = float(np.nanmedian(medians))
    in_band = (medians >= _LOG2_MEDIAN_BAND_LOW) & (medians <= _LOG2_MEDIAN_BAND_HIGH)
    pct_in_band = 100.0 * float(in_band.sum()) / float(len(medians))

    nan_match = (n_nan_in == n_nan_out) and (
        bool((raw.isna().to_numpy() == transformed.isna().to_numpy()).all())
    )

    lines = [
        "CSF SomaScan 7K log2 transform audit",
        "=================================================",
        f"Input parquet shape:    {tuple(raw.shape)}",
        f"Output parquet shape:   {tuple(transformed.shape)}",
        "",
        "NaN-mask preservation (must match exactly):",
        f"  Input NaN cells:      {n_nan_in} / "
        f"{int(raw.shape[0]) * int(raw.shape[1])} "
        f"({100.0 * nan_rate_in:.4f}%)",
        f"  Output NaN cells:     {n_nan_out} / {n_cells_out} "
        f"({100.0 * nan_rate_out:.4f}%)",
        f"  Element-wise mask match: {nan_match}",
        "",
        "Per-protein medians (one value per aptamer, n = "
        f"{len(medians)}; log2 scale):",
        f"  min:    {medians_min:.4f}",
        f"  median: {medians_median:.4f}",
        f"  max:    {medians_max:.4f}",
        f"  Inside sane band [{_LOG2_MEDIAN_BAND_LOW:.0f}, "
        f"{_LOG2_MEDIAN_BAND_HIGH:.0f}]: "
        f"{int(in_band.sum())}/{len(medians)} ({pct_in_band:.2f}%)",
        "",
        "Notes:",
        "  * ADR-0004: no CV filter and no outlier pass are applied here;",
        "    the Cruchaga lab post-QC matrix is inherited as-is.",
        "  * Imputation of the upstream IQR-outlier NaNs is deferred to a later step,",
        "    fit on the train fold only.",
    ]
    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote log2 audit log to %s", log_path)


@hydra.main(version_base=None, config_path="../configs", config_name="log2_transform")
def main(cfg: DictConfig) -> None:
    """Load `somascan_raw.parquet`, log2-transform, save artifacts."""
    set_all_seeds(int(cfg.seed))
    logger.info("log2-transforming CSF SomaScan 7K (seed=%d)", int(cfg.seed))

    data_cfg = cfg.data
    raw_path = Path(str(data_cfg.outputs.somascan_raw_parquet))
    out_path = Path(str(data_cfg.outputs.somascan_log2_parquet))
    fig_path = Path(str(data_cfg.outputs.somascan_log2_medians_figure))
    log_path = Path(str(data_cfg.outputs.somascan_log2_log))

    logger.info("Reading raw SomaScan input from %s", raw_path)
    raw = pd.read_parquet(raw_path)
    logger.info("Input matrix shape: %s", raw.shape)

    n_nan_in, nan_rate_in = _preflight(raw)
    logger.info(
        "Pre-flight OK: shape=%s, NaN rate=%.4f%%",
        raw.shape,
        100.0 * nan_rate_in,
    )

    transformed = log2_transform(raw)
    logger.info("Transformed matrix shape: %s", transformed.shape)

    save_parquet(transformed, out_path)
    logger.info("Wrote log2 matrix to %s", out_path)

    medians = _per_protein_medians(transformed)
    _save_medians_figure(medians, fig_path)
    _write_log(raw, transformed, n_nan_in, nan_rate_in, medians, log_path)

    print(
        f"log2 transform done — X={tuple(transformed.shape)}, "
        f"NaN cells (in/out)={n_nan_in}/{int(transformed.isna().to_numpy().sum())}, "
        f"median(per-protein median)={float(np.nanmedian(medians)):.3f}"
    )


if __name__ == "__main__":
    main()
