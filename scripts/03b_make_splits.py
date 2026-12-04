"""Entry point: build subject-level nested CV splits.

Reads the composition config ``configs/make_splits.yaml`` (base +
``splits:`` block + ADNI data), loads the cohort and the baseline
covariates, derives the binary APOE4 carrier indicator per **ADR-0006** (with
:func:`tfm.data.repeated_splits.build_strat_frame`, shared with
``03e_make_repeated_splits.py``), and delegates the split logic to
:mod:`tfm.data.splits`. Writes:

* ``data/processed/cv_splits.pkl``                      — the canonical
  nested CV structure consumed by every downstream step (including the
  nested-CV runner).
* ``reports/logs/cv_splits_composition.txt``            — per-fold composition
  audit: train/test sizes, marginal and 4-cell rates with Δ vs global and
  the ±5 pp tolerance bar.

The script does not impute, scale, or fit anything — it emits only
RID lists. That is the structural anti-leakage guarantee the rest of the
pipeline rests on.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from tfm.data.repeated_splits import build_strat_frame
from tfm.data.splits import EXPECTED_COHORT_N, make_nested_cv_splits
from tfm.utils.io import ensure_dir, save_pickle
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


_TOLERANCE_PP = 0.05  # ±5 percentage points.


def _fold_composition_rows(
    splits: list[dict], strat_df: pd.DataFrame
) -> tuple[list[dict[str, float]], float]:
    """Compute composition stats per fold; return rows + max |Δ| pp."""
    global_event = float(strat_df["event"].mean())
    global_apoe = float(strat_df["APOE4_carrier"].mean())
    global_cells: dict[tuple[int, int], float] = {}
    for ev in (0, 1):
        for ap in (0, 1):
            mask = (strat_df["event"] == ev) & (strat_df["APOE4_carrier"] == ap)
            global_cells[(ev, ap)] = float(mask.mean())

    rows: list[dict[str, float]] = []
    max_abs_delta = 0.0

    for fold in splits:
        fold_id = int(fold["outer_fold"])
        for side, rid_list in (
            ("train", fold["train_rids"]),
            ("test", fold["test_rids"]),
        ):
            subset = strat_df.loc[rid_list]
            n = len(subset)
            ev_rate = float(subset["event"].mean())
            ap_rate = float(subset["APOE4_carrier"].mean())
            row: dict[str, float] = {
                "outer_fold": fold_id,
                "side": side,
                "n": n,
                "event_rate": ev_rate,
                "delta_event": ev_rate - global_event,
                "apoe4_carrier_rate": ap_rate,
                "delta_apoe4": ap_rate - global_apoe,
            }
            for (ev, ap), p_global in global_cells.items():
                mask = (subset["event"] == ev) & (subset["APOE4_carrier"] == ap)
                p_fold = float(mask.mean())
                row[f"cell_e{ev}_a{ap}_count"] = int(mask.sum())
                row[f"cell_e{ev}_a{ap}_rate"] = p_fold
                row[f"cell_e{ev}_a{ap}_delta"] = p_fold - p_global
                max_abs_delta = max(max_abs_delta, abs(p_fold - p_global))

            max_abs_delta = max(
                max_abs_delta,
                abs(ev_rate - global_event),
                abs(ap_rate - global_apoe),
            )
            rows.append(row)

    return rows, max_abs_delta


def _format_composition_log(
    splits: list[dict],
    strat_df: pd.DataFrame,
    rows: list[dict[str, float]],
    max_abs_delta: float,
    seed: int,
) -> str:
    """Render the composition audit as a fixed-width text log."""
    n = len(strat_df)
    n_events = int(strat_df["event"].sum())
    n_carriers = int(strat_df["APOE4_carrier"].sum())
    global_event = n_events / n
    global_apoe = n_carriers / n

    cell_globals: dict[tuple[int, int], tuple[int, float]] = {}
    for ev in (0, 1):
        for ap in (0, 1):
            mask = (strat_df["event"] == ev) & (strat_df["APOE4_carrier"] == ap)
            cell_globals[(ev, ap)] = (int(mask.sum()), float(mask.mean()))

    lines: list[str] = [
        "Nested CV split composition audit",
        "==============================================",
        f"Cohort N                : {n}  (ADR-0009 expectation: "
        f"{EXPECTED_COHORT_N})",
        f"Events (event=1)        : {n_events}  ({global_event:.4f})",
        f"APOE4 carriers (>=1)    : {n_carriers}  ({global_apoe:.4f})",
        f"Outer folds × inner     : {len(splits)} × {len(splits[0]['inner_folds'])}",
        f"Seed                    : {seed}",
        f"Tolerance bar (±pp)     : {_TOLERANCE_PP * 100:.1f}",
        "",
        "Global 4-cell composition (event × APOE4_carrier):",
    ]
    for (ev, ap), (count, rate) in cell_globals.items():
        lines.append(
            f"  cell (event={ev}, APOE4_carrier={ap}): "
            f"n={count:>3}  rate={rate:.4f}"
        )

    lines += [
        "",
        "Per-fold composition (Δ = fold − global; tolerance bar at "
        f"±{_TOLERANCE_PP * 100:.1f} pp marked with '!'):",
        "",
    ]

    header = (
        f"{'fold':>4}{'side':>6}{'n':>5}{'ev_rate':>9}{'Δ_pp':>8}"
        f"{'ap_rate':>9}{'Δ_pp':>8}"
        f"{'(0,0)':>9}{'(0,1)':>9}{'(1,0)':>9}{'(1,1)':>9}{'maxΔ_pp':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for row in rows:
        deltas = [
            row["delta_event"],
            row["delta_apoe4"],
            row["cell_e0_a0_delta"],
            row["cell_e0_a1_delta"],
            row["cell_e1_a0_delta"],
            row["cell_e1_a1_delta"],
        ]
        row_max_abs = max(abs(d) for d in deltas)
        flag = "!" if row_max_abs > _TOLERANCE_PP else " "

        lines.append(
            f"{int(row['outer_fold']):>4}"
            f"{str(row['side']):>6}"
            f"{int(row['n']):>5}"
            f"{row['event_rate']:>9.4f}"
            f"{row['delta_event'] * 100:>+8.2f}"
            f"{row['apoe4_carrier_rate']:>9.4f}"
            f"{row['delta_apoe4'] * 100:>+8.2f}"
            f"{row['cell_e0_a0_rate']:>9.4f}"
            f"{row['cell_e0_a1_rate']:>9.4f}"
            f"{row['cell_e1_a0_rate']:>9.4f}"
            f"{row['cell_e1_a1_rate']:>9.4f}"
            f"{row_max_abs * 100:>+9.2f}{flag}"
        )

    lines += [
        "",
        f"Max |Δ| across all folds, sides, axes: {max_abs_delta * 100:.2f} pp",
        (
            "Status: WITHIN tolerance."
            if max_abs_delta <= _TOLERANCE_PP
            else "Status: OUT OF tolerance — diagnose stratification before "
            "downstream stages."
        ),
        "",
        "Per-fold sizes (train / val / test) and inner fold counts:",
    ]
    for fold in splits:
        lines.append(
            f"  fold {fold['outer_fold']}: "
            f"train={len(fold['train_rids']):>3}  "
            f"val={len(fold['val_rids']):>3}  "
            f"test={len(fold['test_rids']):>3}  "
            f"inner_folds={len(fold['inner_folds'])}"
        )

    return "\n".join(lines) + "\n"


@hydra.main(version_base=None, config_path="../configs", config_name="make_splits")
def main(cfg: DictConfig) -> None:
    """Build and persist the nested CV split structure."""
    seed = int(cfg.seed)
    set_all_seeds(seed)

    logger.info(
        "Building nested CV splits (n_outer=%d, n_inner=%d, " "seed=%d, strat=%s).",
        int(cfg.splits.n_outer),
        int(cfg.splits.n_inner),
        seed,
        str(cfg.splits.strat),
    )

    data_cfg = cfg.data
    cohort_path = Path(str(data_cfg.outputs.cohort_parquet))
    covariates_path = Path(str(data_cfg.outputs.covariates_parquet))

    # The frame builder lives in tfm.data.repeated_splits, so that 03e
    # rebuilds exactly the same frame for repetitions 2 to 5.
    strat_df = build_strat_frame(cohort_path, covariates_path)

    splits = make_nested_cv_splits(
        strat_df,
        n_outer=int(cfg.splits.n_outer),
        n_inner=int(cfg.splits.n_inner),
        seed=seed,
        strat=str(cfg.splits.strat),
    )

    splits_path = Path(str(data_cfg.outputs.cv_splits_pkl))
    ensure_dir(splits_path.parent)
    save_pickle(splits, splits_path)
    pickle_size = splits_path.stat().st_size
    logger.info("Wrote splits to %s (%d bytes).", splits_path, pickle_size)

    rows, max_abs_delta = _fold_composition_rows(splits, strat_df)
    log_path = Path(str(data_cfg.outputs.cv_splits_composition_log))
    ensure_dir(log_path.parent)
    log_path.write_text(
        _format_composition_log(splits, strat_df, rows, max_abs_delta, seed),
        encoding="utf-8",
    )
    logger.info("Wrote composition log to %s", log_path)

    print(
        f"CV splits: {int(cfg.splits.n_outer)} outer × "
        f"{int(cfg.splits.n_inner)} inner splits → "
        f"{splits_path.as_posix()}; "
        f"max |Δ| vs global = {max_abs_delta * 100:.1f} pp"
    )


if __name__ == "__main__":
    main()
