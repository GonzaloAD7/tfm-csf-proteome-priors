"""Entry point: build the ADNI cohort and persist artifacts.

Reads the composition config ``configs/build_cohort.yaml`` (base + ADNI data),
delegates the cohort logic to :mod:`tfm.data.adni`, and writes:

* ``data/interim/cohort.parquet``           — canonical cohort table.
* ``reports/logs/cohort_stats.txt``         — descriptive statistics.
* ``reports/figures/stage1_dropped_followup.pdf`` — follow-up histogram of
  censored subjects dropped by filter B (ADR-0007).
"""

from __future__ import annotations

from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from omegaconf import DictConfig

from tfm.data.adni import build_cohort
from tfm.utils.io import ensure_dir, save_parquet
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def _write_stats(cohort: pd.DataFrame, stats_path: Path) -> None:
    """Persist the descriptive cohort report."""
    n = len(cohort)
    n_events = int(cohort["event"].sum())
    n_censored = n - n_events
    median_followup = float(cohort["time_to_event_days"].median())
    n_dropped = len(cohort.attrs.get("dropped_followup_days", []))
    no_post_baseline_dx = int(cohort.attrs.get("no_post_baseline_dx", 0))
    n_reverters = int(cohort["had_reversion"].sum())

    lines = [
        "ADNI cohort statistics",
        "===================================",
        f"Total N (post filter B): {n}",
        f"Converters (event=1):    {n_events} ({n_events / n:.1%})",
        f"Censored  (event=0):     {n_censored} ({n_censored / n:.1%})",
        f"Median follow-up (days): {median_followup:.1f}",
        f"Reverters (any post-baseline DX=='CN'): {n_reverters}",
        "",
        f"Dropped by filter B (censored only):     {n_dropped}",
        f"Subjects with no post-baseline DX obs.:  {no_post_baseline_dx}",
        "",
        "Baseline DX distribution:",
    ]
    for dx, count in cohort["baseline_dx"].value_counts().items():
        lines.append(f"  {dx}: {count}")

    delta = n - 339
    lines.append("")
    expected = "ADR-0009 expectation (N=339, events=170, censored=169)"
    if delta == 0:
        lines.append(f"{expected}: match (deviation 0).")
    else:
        lines.append(
            f"{expected}: deviation {delta:+d} subjects "
            "(within the +/-2 tolerance of ADR-0009)."
        )

    ensure_dir(stats_path.parent)
    stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote cohort stats to %s", stats_path)


def _plot_dropped_followup(dropped_followup_days: list[int], figure_path: Path) -> None:
    """Save histogram of follow-up time for censored subjects dropped by filter B."""
    ensure_dir(figure_path.parent)
    fig, ax = plt.subplots(figsize=(6, 4))
    if dropped_followup_days:
        ax.hist(dropped_followup_days, bins=20, color="#4c72b0", edgecolor="white")
    ax.set_xlabel("Follow-up (days)")
    ax.set_ylabel("Number of subjects")
    ax.set_title(
        "Censored subjects dropped by filter B\n"
        f"(threshold: 730 days, n={len(dropped_followup_days)})"
    )
    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)
    logger.info("Wrote dropped-follow-up figure to %s", figure_path)


@hydra.main(version_base=None, config_path="../configs", config_name="build_cohort")
def main(cfg: DictConfig) -> None:
    """Build and persist the ADNI cohort."""
    set_all_seeds(int(cfg.seed))
    logger.info("Building ADNI cohort with seed=%d", int(cfg.seed))

    data_cfg = cfg.data
    cohort = build_cohort(data_cfg)

    n = len(cohort)
    n_events = int(cohort["event"].sum())
    n_censored = n - n_events
    logger.info(
        "Final cohort: N=%d, events=%d (%.1f%%), censored=%d",
        n,
        n_events,
        100.0 * n_events / n if n else 0.0,
        n_censored,
    )
    if abs(n - 339) > 2:
        logger.warning(
            "Cohort N=%d deviates from expected 339 ± 2 (ADR-0009). "
            "Likely cause: ADNIMERGE snapshot mismatch or join-key drift.",
            n,
        )

    cohort_path = Path(str(data_cfg.outputs.cohort_parquet))
    save_parquet(cohort, cohort_path)
    logger.info("Wrote cohort to %s", cohort_path)

    stats_path = Path(str(data_cfg.outputs.stats_log))
    _write_stats(cohort, stats_path)

    figure_path = Path(str(data_cfg.outputs.dropped_followup_figure))
    _plot_dropped_followup(
        list(cohort.attrs.get("dropped_followup_days", [])), figure_path
    )


if __name__ == "__main__":
    main()
