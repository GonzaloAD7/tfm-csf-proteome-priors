"""Entry point: audit of the shared per-fold preprocessing pipeline.

Reads the composition config ``configs/fold_pipeline.yaml`` (base + ADNI data),
loads the repeated splits (ADR-0024) with
:func:`tfm.data.repeated_splits.load_repeated_splits` (sha256-checked) and the
log2 proteome and plates with :func:`tfm.data.fold_pipeline.load_fold_inputs`,
and runs :func:`tfm.data.fold_pipeline.preprocess_fold` (ComBat → train median
→ train z-score) on:

* every outer fold (5 repetitions × 5 = 25) and every inner fold (75), each
  refitting the whole chain on its own train RIDs;
* the outer folds of the repetitions in ``fold_pipeline.pc1_reps`` again with
  ``remove_pc1=True`` (Δ_bio⊥).

Outputs (aggregates only, no RIDs):

* ``reports/tables/fold_pipeline_audit.csv``: one row per fold run with the
  fold audit (plates absent from train or with fewer than 3 train patients,
  imputed fractions, train mean/sd checks, PC1 share, timings);
* ``reports/logs/fold_pipeline_audit.txt``: the checks for repetition 1,
  outer fold 0, per-fold runtimes, plate counts per repetition and the PC1
  block.

The tolerance band is checked for every fold; the log is written first and the script
then stops with an error if any fold is outside it. The script reads no
outcome (pre-G0).
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.fold_pipeline import (
    OUTPUT_DTYPE,
    PIPELINE_VERSION,
    SMALL_PLATE_MIN_TRAIN,
    FoldInputs,
    FoldSpec,
    fold_cache_root,
    fold_matrices,
    iter_folds,
    load_fold_inputs,
    read_fold_inputs,
)
from tfm.data.repeated_splits import load_repeated_splits
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

# Reference value of the outcome-free dominant-axis diagnostic (train of
# repetition 1, outer fold 0): PC1 explains 18.6% of the variance. Reported
# next to the value found here; ``04b_dominant_axis.py`` checks it.
_DESIGN_PC1_SHARE = 0.186
_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Worker state, set once per process by `_init_worker`.
_WORKER_INPUTS: FoldInputs | None = None
_WORKER_CACHE_ROOT: Path | None = None


def _init_worker(log2_path: str, batch_path: str, cache_root: str | None) -> None:
    """Load the inputs once per worker process."""
    global _WORKER_INPUTS, _WORKER_CACHE_ROOT
    _WORKER_INPUTS = read_fold_inputs(Path(log2_path), Path(batch_path))
    _WORKER_CACHE_ROOT = None if cache_root is None else Path(cache_root)


def _run_job(job: tuple[FoldSpec, bool]) -> dict[str, Any]:
    """Run one fold and return its audit row (aggregates only)."""
    spec, remove_pc1 = job
    if _WORKER_INPUTS is None:
        raise RuntimeError("Worker inputs not initialized.")
    fm = fold_matrices(
        _WORKER_INPUTS, spec, remove_pc1=remove_pc1, cache_root=_WORKER_CACHE_ROOT
    )
    return {
        "level": spec.level,
        "variant": "zscore_nopc1" if remove_pc1 else "zscore",
        "rep": spec.rep,
        "outer": spec.outer,
        "inner": -1 if spec.inner is None else spec.inner,
        **fm.audit.as_dict(),
    }


@contextmanager
def _blas_threads(n_threads: int) -> Iterator[None]:
    """Set the BLAS thread variables that spawned workers inherit."""
    saved = {name: os.environ.get(name) for name in _BLAS_ENV_VARS}
    for name in _BLAS_ENV_VARS:
        os.environ[name] = str(n_threads)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _fold_label(row: pd.Series) -> str:
    inner = "" if int(row["inner"]) < 0 else f"/{int(row['inner'])}"
    return f"r{int(row['rep'])} o{int(row['outer'])}{inner}"


def _dod_ok(row: pd.Series, tol: float) -> bool:
    if row["variant"] == "zscore":
        return bool(
            row["train_max_abs_mean"] <= tol and row["train_max_abs_sd_dev"] <= tol
        )
    return bool(row["train_max_abs_mean"] <= tol and row["pc1_max_abs_score"] <= tol)


def _plate_summary(table: pd.DataFrame, level: str) -> list[str]:
    """Held-out patients on absent or small plates, per repetition."""
    sub = table[(table["level"] == level) & (table["variant"] == "zscore")]
    if sub.empty:
        return []
    held = "test" if level == "outer" else "inner-validation"
    lines = [
        f"{level.capitalize()} folds ({len(sub)}): {held} patients whose plate has "
        f"0 train patients (absent; unadjusted, ADR-0014), 1–2 train patients "
        f"(< {SMALL_PLATE_MIN_TRAIN}), and left unadjusted by ComBat "
        "(absent or 1 train patient).",
        f"  {'rep':>3} {'folds':>5} {'held-out':>8} {'absent':>7} {'<3':>5} "
        f"{'unadj':>6} {'folds w/ absent':>15} {'max absent/fold':>15}",
    ]
    for rep, g in sub.groupby("rep"):
        lines.append(
            f"  {int(rep):>3} {len(g):>5} {int(g['n_test'].sum()):>8} "
            f"{int(g['n_test_plate_absent'].sum()):>7} "
            f"{int(g['n_test_plate_lt3'].sum()):>5} "
            f"{int(g['n_test_unadjusted'].sum()):>6} "
            f"{int((g['n_test_plate_absent'] > 0).sum()):>15} "
            f"{int(g['n_test_plate_absent'].max()):>15}"
        )
    lines.append(
        f"  {'all':>3} {len(sub):>5} {int(sub['n_test'].sum()):>8} "
        f"{int(sub['n_test_plate_absent'].sum()):>7} "
        f"{int(sub['n_test_plate_lt3'].sum()):>5} "
        f"{int(sub['n_test_unadjusted'].sum()):>6} "
        f"{int((sub['n_test_plate_absent'] > 0).sum()):>15} "
        f"{int(sub['n_test_plate_absent'].max()):>15}"
    )
    lines.append(
        f"  Train plates with < {SMALL_PLATE_MIN_TRAIN} train patients per fold: "
        f"min {int(sub['n_train_plates_lt3'].min())}, "
        f"max {int(sub['n_train_plates_lt3'].max())}; train plates per fold: "
        f"{int(sub['n_train_plates'].min())}–{int(sub['n_train_plates'].max())}; "
        f"reference plate size: {int(sub['ref_plate_n_train'].min())}–"
        f"{int(sub['ref_plate_n_train'].max())} train patients."
    )
    return lines


def _format_log(
    *,
    cfg: DictConfig,
    inputs: FoldInputs,
    table: pd.DataFrame,
    tol: float,
    n_workers: int,
    wall_seconds: float,
) -> str:
    fp = cfg.fold_pipeline
    lines = [
        "Shared per-fold preprocessing pipeline: audit",
        "========================================================",
        "",
        f"Run date (UTC)     : {datetime.now(tz=UTC).isoformat()}",
        f"Git SHA (HEAD)     : {_resolve_git_sha()}",
        f"Global seed        : {int(cfg.seed)}",
        f"Pipeline version   : {PIPELINE_VERSION}",
        f"Output dtype       : {np.dtype(OUTPUT_DTYPE).name}",
        f"Input fingerprint  : {inputs.input_sha256}",
        f"  somascan_log2    : {cfg.data.outputs.somascan_log2_parquet} "
        f"({inputs.X_log2.shape[0]} × {inputs.X_log2.shape[1]}, "
        f"{100.0 * float(inputs.X_log2.isna().to_numpy().mean()):.2f}% NaN)",
        f"  batch_metadata   : {cfg.data.outputs.batch_metadata_parquet} "
        f"({inputs.batch.nunique()} plates)",
        f"Splits             : load_repeated_splits (sha256-pinned, "
        f"{len(cfg.splits.repeated.seeds)} repetitions)",
        f"Levels             : {list(fp.levels)}; PC1 variant on the outer folds "
        f"of repetitions {list(fp.pc1_reps)}",
        "Cache              : "
        + (str(cfg.data.outputs.fold_cache_dir) if fp.use_cache else "off"),
        f"Workers            : {n_workers} × {int(fp.blas_threads_per_worker)} BLAS "
        "thread(s)",
        f"Wall time          : {wall_seconds:.0f} s for {len(table)} fold runs",
        "",
        "Chain (fixed): ComBat fitted on train (reference = largest train plate, "
        "ADR-0013/0014) → per-protein median fitted on train (ADR-0016) → "
        "z-score fitted on train (ddof = 0) → optional removal of the train PC1. "
        "Inner folds refit the whole chain on inner-train.",
        "",
    ]

    ref_row = table[
        (table["level"] == "outer")
        & (table["variant"] == "zscore")
        & (table["rep"] == 1)
        & (table["outer"] == 0)
    ]
    lines.append("Checks — repetition 1, outer fold 0 (base variant):")
    if ref_row.empty:
        lines.append("  not run (outer level not requested).")
    else:
        r = ref_row.iloc[0]
        lines += [
            f"  n_train {int(r['n_train'])}, n_test {int(r['n_test'])}, "
            f"{int(r['n_proteins'])} proteins; no NaN or inf in either output "
            "(checked inside preprocess_fold).",
            f"  train max |column mean| = {r['train_max_abs_mean']:.2e}, "
            f"max |column sd − 1| = {r['train_max_abs_sd_dev']:.2e} "
            f"(band ±{tol:.0e}) — " + ("PASS" if _dod_ok(r, tol) else "FAIL"),
            f"  test patients on a plate absent from train: "
            f"{int(r['n_test_plate_absent'])}; on a plate with 1–2 train "
            f"patients: {int(r['n_test_plate_lt3'])}.",
            f"  runtime {r['seconds_total']:.1f} s (ComBat "
            f"{r['seconds_combat']:.1f}, imputation {r['seconds_impute']:.1f}, "
            f"z-score {r['seconds_zscore']:.1f}).",
        ]
    lines.append("")

    n_fail = int((~table.apply(_dod_ok, axis=1, tol=tol)).sum())
    lines.append(
        f"Tolerance band in every fold run: {len(table) - n_fail} of {len(table)} PASS"
        + ("" if n_fail == 0 else f", {n_fail} FAIL")
        + f" (base: max |mean| and |sd − 1| ≤ {tol:.0e}; PC1 variant: max |mean| "
        f"and max |PC1 score| ≤ {tol:.0e})."
    )
    for (level, variant), g in table.groupby(["level", "variant"], sort=False):
        lines.append(
            f"  {level:<5} {variant:<12} {len(g):>3} runs: max |mean| "
            f"{g['train_max_abs_mean'].max():.2e}, max |sd − 1| "
            f"{g['train_max_abs_sd_dev'].max():.2e}; runtime median "
            f"{g['seconds_total'].median():.1f} s (min "
            f"{g['seconds_total'].min():.1f}, max {g['seconds_total'].max():.1f}); "
            f"zero-variance proteins: {int(g['n_zero_variance'].max())}; cache "
            f"hits {int(g['cache_hit'].sum())}."
        )
    lines.append("")

    for level in ("outer", "inner"):
        block = _plate_summary(table, level)
        if block:
            lines += block
            lines.append("")

    pc1 = table[table["variant"] == "zscore_nopc1"]
    if not pc1.empty:
        lines.append(
            "PC1 variant (Δ_bio⊥): share of train variance on the removed PC1 "
            f"(reference, repetition 1 outer fold 0: {100 * _DESIGN_PC1_SHARE:.1f}%), "
            "max |score| on it after removal (train and test), max |sd − 1| "
            "(columns are not re-standardized after the removal)."
        )
        for _, r in pc1.iterrows():
            lines.append(
                f"  {_fold_label(r):<8} PC1 {100 * r['pc1_explained_variance']:.2f}%, "
                f"max |score| {r['pc1_max_abs_score']:.2e}, max |sd − 1| "
                f"{r['train_max_abs_sd_dev']:.2f}, {r['seconds_total']:.1f} s"
            )
        lines.append("")

    lines += [
        "Per-fold runs (held-out = outer test or inner validation; absent / <3 = "
        "held-out patients whose plate has 0 / 1–2 train patients; NaN% = cells "
        "imputed):",
        f"  {'fold':<9}{'variant':<13}{'train':>6}{'held':>5}{'ref':>4}"
        f"{'absent':>7}{'<3':>4}{'NaN% tr':>8}{'NaN% te':>8}{'|mean|':>10}"
        f"{'|sd-1|':>10}{'s':>6}",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"  {_fold_label(r):<9}{r['variant']:<13}{int(r['n_train']):>6}"
            f"{int(r['n_test']):>5}{int(r['ref_plate_n_train']):>4}"
            f"{int(r['n_test_plate_absent']):>7}{int(r['n_test_plate_lt3']):>4}"
            f"{100 * r['train_nan_fraction']:>8.2f}"
            f"{100 * r['test_nan_fraction']:>8.2f}"
            f"{r['train_max_abs_mean']:>10.1e}{r['train_max_abs_sd_dev']:>10.1e}"
            f"{r['seconds_total']:>6.1f}"
        )
    return "\n".join(lines) + "\n"


@hydra.main(version_base=None, config_path="../configs", config_name="fold_pipeline")
def main(cfg: DictConfig) -> None:
    """Run the pipeline on every fold and write the audit."""
    set_all_seeds(int(cfg.seed))
    fp = cfg.fold_pipeline
    tol = float(fp.check_tol)
    levels = [str(level) for level in fp.levels]
    pc1_reps = {int(r) for r in fp.pc1_reps}

    splits_by_rep = load_repeated_splits(cfg)
    inputs = load_fold_inputs(cfg)
    jobs: list[tuple[FoldSpec, bool]] = [
        (spec, False) for level in levels for spec in iter_folds(splits_by_rep, level)
    ]
    jobs += [
        (spec, True)
        for spec in iter_folds(splits_by_rep, "outer")
        if spec.rep in pc1_reps
    ]
    if fp.max_jobs is not None:
        jobs = jobs[: int(fp.max_jobs)]
        logger.warning("Smoke run: only the first %d fold runs.", len(jobs))
    cache_root = fold_cache_root(cfg) if bool(fp.use_cache) else None
    n_workers = max(1, min(int(fp.n_workers), len(jobs)))
    logger.info(
        "Fold pipeline audit — %d fold runs (levels %s, PC1 variant on "
        "repetitions %s), %d worker(s), cache %s.",
        len(jobs),
        levels,
        sorted(pc1_reps),
        n_workers,
        cache_root if cache_root is not None else "off",
    )

    init_args = (
        str(cfg.data.outputs.somascan_log2_parquet),
        str(cfg.data.outputs.batch_metadata_parquet),
        None if cache_root is None else str(cache_root),
    )
    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    if n_workers == 1:
        _init_worker(*init_args)
        results: Iterator[dict[str, Any]] = map(_run_job, jobs)
        for i, row in enumerate(results, start=1):
            rows.append(row)
            logger.info(
                "[%d/%d] rep %d outer %d inner %d %s: %.1f s",
                i,
                len(jobs),
                row["rep"],
                row["outer"],
                row["inner"],
                row["variant"],
                row["seconds_total"],
            )
    else:
        with (
            _blas_threads(int(fp.blas_threads_per_worker)),
            ProcessPoolExecutor(
                max_workers=n_workers, initializer=_init_worker, initargs=init_args
            ) as pool,
        ):
            for i, row in enumerate(pool.map(_run_job, jobs), start=1):
                rows.append(row)
                logger.info(
                    "[%d/%d] rep %d outer %d inner %d %s: %.1f s",
                    i,
                    len(jobs),
                    row["rep"],
                    row["outer"],
                    row["inner"],
                    row["variant"],
                    row["seconds_total"],
                )
    wall_seconds = time.perf_counter() - t_start

    table = pd.DataFrame(rows)
    table_path = Path(str(fp.audit_table))
    log_path = Path(str(fp.audit_log))
    ensure_dir(table_path.parent)
    ensure_dir(log_path.parent)
    table.to_csv(table_path, index=False, float_format="%.6g")
    log_path.write_text(
        _format_log(
            cfg=cfg,
            inputs=inputs,
            table=table,
            tol=tol,
            n_workers=n_workers,
            wall_seconds=wall_seconds,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote %s and %s (%.0f s).", log_path, table_path, wall_seconds)

    failed = table[~table.apply(_dod_ok, axis=1, tol=tol)]
    if not failed.empty:
        raise RuntimeError(
            f"{len(failed)} fold run(s) outside the tolerance band ±{tol:.0e}; see "
            f"{log_path}."
        )
    logger.info("Fold pipeline audit done: every fold within the tolerance band.")


if __name__ == "__main__":
    main()
