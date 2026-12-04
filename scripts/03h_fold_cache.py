"""Fill the fold cache with one variant of the fold matrices.

Builds, through the fold pipeline's own cache
(:func:`tfm.data.fold_pipeline.fold_matrices` with
``cache_root=fold_cache_root(cfg)``), the matrices of the requested
repetitions and levels, so that a heavy run on another machine reads exactly
the matrices built here instead of recomputing them (an SVD can differ in its
last bits between machines). For Δ_bio⊥ (the preregistered sensitivity,
ADR-0025): repetition 1, its 5 outer and 15 inner folds, with the
train-fold PC1 removed (cache files ``zscore_nopc1_{train,test}.parquet`` and
``zscore_nopc1_meta.json`` next to the main ones).

Outcome-free: it reads the log2 proteome, the plates and the splits only. A
fold already in the cache with the same key is read, not rebuilt. Workers are
loky processes with one BLAS thread each, as in the runner
(``nested_cv.threads_per_worker``), so the matrices are those a run would
have built itself.

The log holds aggregates of the pipeline's audit per fold (no RIDs): the share
of train variance carried by the removed PC1, the largest |mean| of a train
column, the largest |sd − 1|, the largest |score| left on the removed PC1,
cache hit and seconds. It checks that every train column stays centred and,
for the outer folds, that the PC1 share equals the dominant-axis table of
``04b_dominant_axis.py`` (computed on the same train matrices); a failed
check raises after
the log is written.

Usage::

    python scripts/03h_fold_cache.py
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import joblib
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.fold_pipeline import (
    FoldSpec,
    fold_cache_dir,
    fold_cache_root,
    fold_matrices,
    iter_folds,
    read_fold_inputs,
)
from tfm.data.repeated_splits import load_repeated_splits
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: Audit columns written to the log, in order.
_AUDIT_COLUMNS: tuple[str, ...] = (
    "pc1_explained_variance",
    "train_max_abs_mean",
    "train_max_abs_sd_dev",
    "pc1_max_abs_score",
    "cache_hit",
    "seconds_total",
)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _fmt(value: Any, spec: str) -> str:
    """A number in ``spec``, or ``-`` when it is missing."""
    if value is None or not np.isfinite(float(value)):
        return "-"
    return format(float(value), spec)


def variant_label(remove_pc1: bool) -> str:
    """Cache variant of the fold pipeline (the file prefix)."""
    return "zscore_nopc1" if remove_pc1 else "zscore"


def fold_specs(
    splits_by_rep: dict[int, Any], reps: Sequence[int], levels: Sequence[str]
) -> list[FoldSpec]:
    """The folds to build: every fold of ``reps`` at each of ``levels``.

    Raises:
        ValueError: If a repetition is not in the splits or a level repeats.
    """
    missing = [int(r) for r in reps if int(r) not in splits_by_rep]
    if missing:
        raise ValueError(f"Repetitions {missing} are not in the splits.")
    if len(set(levels)) != len(levels):
        raise ValueError(f"Levels repeat: {list(levels)}.")
    chosen = {int(r): splits_by_rep[int(r)] for r in reps}
    specs: list[FoldSpec] = []
    for level in levels:
        specs += list(iter_folds(chosen, level))  # type: ignore[arg-type]
    return specs


def build_fold(
    log2_path: str,
    batch_path: str,
    spec: FoldSpec,
    remove_pc1: bool,
    cache_root: str,
) -> dict[str, Any]:
    """Build (or read) one fold through the cache; aggregates only."""
    inputs = read_fold_inputs(Path(log2_path), Path(batch_path))
    fm = fold_matrices(inputs, spec, remove_pc1=remove_pc1, cache_root=Path(cache_root))
    return {
        "level": spec.level,
        "rep": int(spec.rep),
        "outer": int(spec.outer),
        "inner": -1 if spec.inner is None else int(spec.inner),
        "n_train": int(fm.audit.n_train),
        "n_test": int(fm.audit.n_test),
        "pc1_removed": bool(fm.audit.pc1_removed),
        **{key: fm.audit.as_dict()[key] for key in _AUDIT_COLUMNS},
    }


def check_pc1_shares(
    table: pd.DataFrame, dominant_axis: pd.DataFrame, tol: float
) -> tuple[list[str], bool]:
    """Outer folds: the removed PC1's share against the dominant-axis ``var_pc1``.

    Returns:
        The log lines and whether every outer fold matches within ``tol``.
    """
    reference = dominant_axis.drop_duplicates(["rep", "outer_fold"]).set_index(
        ["rep", "outer_fold"]
    )["var_pc1"]
    outer = table[table["level"] == "outer"]
    lines, ok = [], True
    for row in outer.itertuples(index=False):
        key = (int(row.rep), int(row.outer))
        if key not in reference.index:
            lines.append(f"  rep {key[0]} fold {key[1]}: not in the reference")
            ok = False
            continue
        ref = float(reference.loc[key])
        got = float(row.pc1_explained_variance)
        match = abs(got - ref) <= tol
        ok &= match
        lines.append(
            f"  rep {key[0]} fold {key[1]}: removed {got:.6f}, reference {ref:.6f}, "
            f"|diff| {abs(got - ref):.1e} {'MATCH' if match else 'DIFFER'}"
        )
    return lines, ok


def run_fold_cache(cfg: DictConfig) -> pd.DataFrame:
    """Build the requested folds into the cache, check them and log them.

    Args:
        cfg: The composed config (``configs/fold_cache.yaml``).

    Returns:
        One row per fold with the audit aggregates.

    Raises:
        RuntimeError: If a check fails (after the log is written).
    """
    block = cfg.fold_cache
    reps = [int(r) for r in block.reps]
    levels = [str(level) for level in block.levels]
    remove_pc1 = bool(block.remove_pc1)
    n_jobs = int(block.n_jobs)
    threads = int(block.threads_per_worker)
    outputs = cfg.data.outputs
    log2_path = str(outputs.somascan_log2_parquet)
    batch_path = str(outputs.batch_metadata_parquet)
    cache_root = fold_cache_root(cfg)
    splits = load_repeated_splits(cfg)
    specs = fold_specs(splits, reps, levels)
    inputs = read_fold_inputs(Path(log2_path), Path(batch_path))

    t0 = datetime.now(UTC)
    if n_jobs == 1:
        rows = [
            build_fold(log2_path, batch_path, s, remove_pc1, str(cache_root))
            for s in specs
        ]
    else:
        with joblib.parallel_config(backend="loky", inner_max_num_threads=threads):
            rows = joblib.Parallel(n_jobs=n_jobs, max_nbytes=None)(
                joblib.delayed(build_fold)(
                    log2_path, batch_path, s, remove_pc1, str(cache_root)
                )
                for s in specs
            )
    wall = (datetime.now(UTC) - t0).total_seconds()
    table = pd.DataFrame(rows).sort_values(["rep", "outer", "inner"], kind="stable")
    variant = variant_label(remove_pc1)

    checks: list[tuple[str, bool]] = []
    mean_tol = float(block.max_abs_mean_tol)
    worst_mean = float(table["train_max_abs_mean"].max())
    checks.append(
        (
            f"every train column centred (max |mean| {worst_mean:.2e} <= "
            f"{mean_tol:g})",
            bool((table["train_max_abs_mean"] <= mean_tol).all()),
        )
    )
    removed_ok = bool((table["pc1_removed"] == remove_pc1).all())
    checks.append((f"pc1_removed is {remove_pc1} in every fold", removed_ok))
    pc1_lines: list[str] = []
    if remove_pc1 and (table["level"] == "outer").any():
        dominant = pd.read_csv(Path(str(block.dominant_axis_table)))
        pc1_lines, pc1_ok = check_pc1_shares(
            table, dominant, float(block.pc1_share_tol)
        )
        checks.append(("outer PC1 shares equal the dominant-axis var_pc1", pc1_ok))
    files = [
        fold_cache_dir(
            cache_root, int(r.rep), int(r.outer), None if r.inner < 0 else int(r.inner)
        )
        / f"{variant}_{part}"
        for r in table.itertuples(index=False)
        for part in ("train.parquet", "test.parquet", "meta.json")
    ]
    present = sum(path.is_file() for path in files)
    checks.append(
        (f"{present} of {len(files)} cache files present", present == len(files))
    )

    header = (
        f"{'level':<6}{'rep':>4}{'outer':>6}{'inner':>6}{'train':>7}{'test':>6}"
        f"{'PC1 share':>11}{'max|mean|':>11}{'max|sd-1|':>11}{'max|score|':>12}"
        f"{'hit':>5}{'s':>7}"
    )
    lines = [
        "Fold cache, variant " + repr(variant),
        "=" * 72,
        f"Run (UTC)        : {t0.isoformat(timespec='seconds')}",
        f"Git SHA (HEAD)   : {_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Input fingerprint: {inputs.input_sha256}",
        f"Folds            : repetitions {reps}, levels {levels}: {len(table)} folds "
        f"({int((table['level'] == 'outer').sum())} outer, "
        f"{int((table['level'] == 'inner').sum())} inner)",
        f"Variant          : {variant} (train-fold PC1 removed: {remove_pc1}; "
        "not re-standardized)",
        f"Workers          : {n_jobs} x {threads} BLAS thread(s); wall {wall:.1f} s; "
        f"cache hits {int(table['cache_hit'].sum())} of {len(table)}",
        "",
        "Per fold (aggregates of the pipeline's audit; outcome-free):",
        "",
        header,
        "-" * len(header),
    ]
    for r in table.itertuples(index=False):
        share = _fmt(r.pc1_explained_variance, ".6f")
        score = _fmt(r.pc1_max_abs_score, ".2e")
        lines.append(
            f"{r.level:<6}{int(r.rep):>4}{int(r.outer):>6}"
            f"{('-' if r.inner < 0 else str(int(r.inner))):>6}"
            f"{int(r.n_train):>7}{int(r.n_test):>6}{share:>11}"
            f"{r.train_max_abs_mean:>11.2e}{r.train_max_abs_sd_dev:>11.4f}{score:>12}"
            f"{('yes' if r.cache_hit else 'no'):>5}{r.seconds_total:>7.1f}"
        )
    if pc1_lines:
        lines += [
            "",
            "PC1 share of the outer train folds against the dominant-axis table "
            "(reports/tables/dominant_axis.csv):",
            *pc1_lines,
        ]
    lines += ["", "Checks:"]
    lines += [f"  {'OK  ' if ok else 'FAIL'} {text}" for text, ok in checks]
    log_path = Path(
        str(block.outputs.log).format(variant=variant.replace("zscore_", ""))
    )
    ensure_dir(log_path.parent)
    log_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    logger.info("Wrote the fold-cache log to %s", log_path)
    failed = [text for text, ok in checks if not ok]
    if failed:
        raise RuntimeError(f"Fold cache checks failed: {failed}.")
    return table.reset_index(drop=True)


@hydra.main(version_base=None, config_path="../configs", config_name="fold_cache")
def main(cfg: DictConfig) -> None:
    """Fill the fold cache with the configured variant."""
    set_all_seeds(int(cfg.seed))
    run_fold_cache(cfg)


if __name__ == "__main__":
    main()
