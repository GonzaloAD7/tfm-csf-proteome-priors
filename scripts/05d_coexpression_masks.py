"""Entry point: co-expression masks of every fold (outcome-free, pre-G0).

Reads the composition config ``configs/coexpression_masks.yaml`` (base + ADNI
data) and, for every outer and inner fold of the 5 repetitions (ADR-0024,
sha256-checked), takes the fold's z-scored train matrix from the shared fold
pipeline (through the fold cache) and builds, with
:func:`tfm.data.coexpression.build_fold_coexpression`:

* ``primary`` (the H2 arm, ``coexp_v01`` … ``coexp_v10``): Spearman
  correlation among the 5,305 assigned proteins on the train rows; for each
  expert node of size c_j, a seed protein drawn at random and its c_j − 1 most
  correlated proteins by |ρ|;
* ``resid`` (exploratory, ``coexp_resid_vNN``): the same seeds, correlations
  after removing the train PC1;
* ``hclust`` (exploratory, ``coexp_hclust``): average linkage on 1 − |ρ| cut
  at K = 576 groups.

Every mask is written to ``data/interim/coexp/`` (``manifest.csv`` holds the
sha256 of each file and the key of the train matrix that built it). The
coverage (share of the assigned proteins in at least one module), the mean
pairwise Jaccard between modules, the checks (module sizes equal the
expert sizes; the dense block is the same 1,700 proteins) and, on the outer
folds, the coherence of every node are logged.

Inputs read: ``somascan_log2.parquet`` and ``batch_metadata.parquet`` (fold
pipeline; the fold cache when present), the split files, the expert mask and
``unassigned_rows.npy`` (sha256 against the mask manifest), the previous
co-expression manifest (determinism check) and, for an outcome-free
cross-check of the PC1 share, ``reports/tables/dominant_axis.csv``. No
cohort, covariate or outcome file is opened
(``test_coexpression_script_reads_no_outcome``).

Outputs (aggregates only, no RIDs):

* ``data/interim/coexp/*.npz`` and ``manifest.csv`` (not versioned);
* ``reports/tables/coexpression_masks.csv``: one row per fold and mask (and
  the expert mask on the folds where coherence is computed);
* ``reports/tables/coexpression_masks_summary.tex``: the thesis table;
* ``reports/logs/coexpression_masks.txt``.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import scipy
from omegaconf import DictConfig
from scipy import sparse

from tfm.data.coexpression import (
    COEXP_VERSION,
    MANIFEST_NAME,
    N_VERSIONS,
    SIZED_VARIANTS,
    TUNING_VERSION,
    VARIANTS,
    ExpertLayout,
    build_fold_coexpression,
    coexp_mask_checks,
    read_expert_layout,
    read_manifest,
    write_fold_masks,
    write_manifest,
)
from tfm.data.fold_pipeline import (
    PIPELINE_VERSION,
    FoldSpec,
    fold_cache_root,
    fold_matrices,
    iter_folds,
    read_fold_inputs,
)
from tfm.data.masks import best_match_jaccard, module_summary, sha256_file
from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.dominant_axis import node_coherence
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_LEAD_COLUMNS = (
    "rep",
    "outer_fold",
    "inner_fold",
    "level",
    "mask_id",
    "variant",
    "version",
    "n_train",
)
_CHECKS = ("shape", "sizes_match", "dense_block_zero", "assigned_only")
_VARIANT_LABELS = {
    "expert": "Experta (referencia)",
    "primary": "Co-expresión (H2)",
    "resid": "Co-expresión sin PC1 (exploratoria)",
    "hclust": "Agrupación jerárquica (exploratoria)",
}


# -----------------------------------------------------------------------------
# Workers.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerSettings:
    log2_path: str
    batch_path: str
    masks_dir: str
    expert_mask: str
    layout_sha256: str
    cache_dir: str
    fold_cache_root: str | None
    base_seed: int
    versions: tuple[int, ...]
    variants: tuple[str, ...]
    jaccard_threshold: float


@dataclass(frozen=True)
class Job:
    spec: FoldSpec
    coherence: bool


_WORKER: dict[str, Any] = {}


def _init_worker(settings: WorkerSettings) -> None:
    """Load the proteome, plates and expert mask once per worker process."""
    _WORKER["inputs"] = read_fold_inputs(
        Path(settings.log2_path), Path(settings.batch_path)
    )
    masks_dir = Path(settings.masks_dir)
    expert = sparse.load_npz(masks_dir / f"{settings.expert_mask}.npz")
    layout = ExpertLayout.from_mask(expert, np.load(masks_dir / "unassigned_rows.npy"))
    if layout.sha256 != settings.layout_sha256:
        raise RuntimeError("The expert layout changed while the run was starting.")
    _WORKER["expert"] = expert.toarray().astype(bool)
    _WORKER["layout"] = layout
    _WORKER["settings"] = settings


def _quartiles(values: np.ndarray, prefix: str) -> dict[str, float]:
    q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        f"{prefix}_q25": float(q25),
        f"{prefix}_q50": float(q50),
        f"{prefix}_q75": float(q75),
    }


def _shared_between_versions(masks: Sequence[np.ndarray]) -> dict[str, float]:
    """Share of one version's connections present in another (same sizes)."""
    if len(masks) < 2:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan")}
    shares = [
        float(np.count_nonzero(a & b) / np.count_nonzero(a))
        for a, b in combinations(masks, 2)
    ]
    return {"mean": float(np.mean(shares)), "min": min(shares), "max": max(shares)}


def _run_job(job: Job) -> dict[str, Any]:
    """Build, write and summarize the co-expression masks of one fold."""
    settings: WorkerSettings = _WORKER["settings"]
    layout: ExpertLayout = _WORKER["layout"]
    expert: np.ndarray = _WORKER["expert"]
    spec = job.spec
    t0 = time.perf_counter()
    cache_root = (
        None if settings.fold_cache_root is None else Path(settings.fold_cache_root)
    )
    fm = fold_matrices(_WORKER["inputs"], spec, cache_root=cache_root)
    t_pre = time.perf_counter() - t0
    fold = build_fold_coexpression(
        fm.X_train,
        layout,
        rep=spec.rep,
        outer=spec.outer,
        inner=spec.inner,
        base_seed=settings.base_seed,
        versions=settings.versions,
        variants=settings.variants,
    )
    t_build = time.perf_counter() - t0 - t_pre
    manifest_rows = write_fold_masks(fold, Path(settings.cache_dir))
    sha_by_id = {row["mask_id"]: row["sha256"] for row in manifest_rows}

    X = fm.X_train.to_numpy(dtype=np.float64) if job.coherence else None
    base = {
        "rep": spec.rep,
        "outer_fold": spec.outer,
        "inner_fold": spec.inner,
        "level": spec.level,
        "n_train": fold.n_train,
    }
    rows: list[dict[str, Any]] = []
    if X is not None:
        expert_row: dict[str, Any] = base | {
            "mask_id": settings.expert_mask,
            "variant": "expert",
            "version": None,
        }
        expert_row |= module_summary(
            expert, layout.n_assigned, settings.jaccard_threshold
        )
        expert_row |= _quartiles(node_coherence(X, expert), "coherence")
        rows.append(expert_row)
    for item in fold.masks:
        row: dict[str, Any] = base | {
            "mask_id": item.mask_id,
            "variant": item.variant,
            "version": item.version,
        }
        row |= module_summary(item.mask, layout.n_assigned, settings.jaccard_threshold)
        row |= coexp_mask_checks(
            item.mask, layout, sized=item.variant in SIZED_VARIANTS
        )
        best = best_match_jaccard(item.mask, expert)
        row["expert_best_jaccard_q50"] = float(np.median(best))
        row["expert_best_jaccard_max"] = float(best.max())
        if X is not None:
            row |= _quartiles(node_coherence(X, item.mask), "coherence")
        row["sha256"] = sha_by_id[item.mask_id]
        rows.append(row)

    shared = {
        variant: _shared_between_versions(
            [m.mask for m in fold.masks if m.variant == variant]
        )
        for variant in SIZED_VARIANTS
        if variant in settings.variants
    }
    fold_row = base | {
        "n_constant": fold.n_constant,
        "pc1_explained_variance": fold.pc1_explained_variance,
        "fold_cache_hit": bool(fm.audit.cache_hit),
        "seconds_preprocess": t_pre,
        "seconds_build": t_build,
        "seconds_total": time.perf_counter() - t0,
        **{f"seconds_{k}": v for k, v in fold.seconds.items()},
        **{
            f"shared_{variant}_{stat}": value
            for variant, stats in shared.items()
            for stat, value in stats.items()
        },
    }
    return {"manifest": manifest_rows, "summary": rows, "fold": fold_row}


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


# -----------------------------------------------------------------------------
# Table, LaTeX summary and log.
# -----------------------------------------------------------------------------


def build_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per fold and mask, sorted by fold, variant and version."""
    table = pd.DataFrame(list(rows))
    table["inner_fold"] = table["inner_fold"].astype("Int64")
    table["version"] = table["version"].astype("Int64")
    order = {"expert": -1} | {v: i for i, v in enumerate(VARIANTS)}
    table["_variant"] = table["variant"].map(order)
    table["_inner"] = table["inner_fold"].fillna(-1).astype(int)
    table = table.sort_values(
        ["rep", "outer_fold", "_inner", "_variant", "version"], kind="stable"
    ).drop(columns=["_variant", "_inner"])
    lead = [c for c in _LEAD_COLUMNS if c in table.columns]
    rest = [c for c in table.columns if c not in lead and c != "sha256"]
    tail = ["sha256"] if "sha256" in table.columns else []
    return table[lead + rest + tail].reset_index(drop=True)


def _es(value: float, decimals: int) -> str:
    """Spanish decimal comma."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _es_int(value: float) -> str:
    """Spanish thousands separator."""
    return f"{int(round(value)):,}".replace(",", ".")


def _span(series: pd.Series, decimals: int, scale: float = 1.0) -> str:
    s = series.dropna() * scale
    if s.empty:
        return "--"
    if s.min() == s.max():
        return _es(float(s.iloc[0]), decimals)
    return (
        f"{_es(float(s.median()), decimals)} "
        f"({_es(float(s.min()), decimals)}--{_es(float(s.max()), decimals)})"
    )


def summary_tex(table: pd.DataFrame, expert: Mapping[str, float]) -> str:
    """The thesis summary table (Spanish, decimal comma, no RIDs)."""
    lines = [
        "% Generated by scripts/05d_coexpression_masks.py; do not edit.",
        "% Medians over the masks, (min--max) for coverage and pairs; Jaccard and",
        "% coherence are medians (coherence: of each outer fold's node median).",
        "\\begin{tabular}{p{3.2cm} r l r l r}",
        "\\hline",
        "Variante & Máscaras & Cobertura (\\%) & Jaccard medio & "
        "Pares con $J > 0{,}2$ & Coherencia \\\\",
        "\\hline",
    ]
    outer = table[table["level"] == "outer"]
    expert_coh = outer.loc[outer["variant"] == "expert", "coherence_q50"].dropna()
    lines.append(
        f"{_VARIANT_LABELS['expert']} & 1 & 100,0 & "
        f"{_es(expert['mean_jaccard'], 4)} & "
        f"{_es_int(expert['n_pairs_jaccard_gt'])} & "
        f"{_es(float(expert_coh.median()), 3) if len(expert_coh) else '--'} \\\\"
    )
    for variant in VARIANTS:
        part = table[table["variant"] == variant]
        if part.empty:
            continue
        coh = part.loc[part["level"] == "outer", "coherence_q50"].dropna()
        pairs = part["n_pairs_jaccard_gt"]
        pairs_text = (
            _es_int(pairs.iloc[0])
            if pairs.min() == pairs.max()
            else f"{_es_int(pairs.median())} ({_es_int(pairs.min())}--"
            f"{_es_int(pairs.max())})"
        )
        lines.append(
            f"{_VARIANT_LABELS[variant]} & {_es_int(len(part))} & "
            f"{_span(part['coverage'], 1, 100.0)} & "
            f"{_es(float(part['mean_jaccard'].median()), 4)} & {pairs_text} & "
            f"{_es(float(coh.median()), 3) if len(coh) else '--'} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", ""]
    return "\n".join(lines)


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _stat(series: pd.Series, fmt: str = ".4f", scale: float = 1.0) -> str:
    s = series.dropna().astype(float) * scale
    if s.empty:
        return "n/a"
    return (
        f"median {s.median():{fmt}}, min {s.min():{fmt}}, max {s.max():{fmt}} "
        f"(n = {len(s)})"
    )


def determinism_lines(
    previous: pd.DataFrame, manifest_rows: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Compare the files written now with the previous manifest's entries."""
    if previous.empty:
        return ["  No previous manifest: first build."]
    old = previous.set_index("file")
    same = changed_inputs = changed_bytes = new = 0
    for row in manifest_rows:
        name = str(row["file"])
        if name not in old.index:
            new += 1
            continue
        if str(old.loc[name, "key"]) != str(row["key"]):
            changed_inputs += 1
        elif str(old.loc[name, "sha256"]) == str(row["sha256"]):
            same += 1
        else:
            changed_bytes += 1
    lines = [
        f"  Same key and same sha256 as the previous build: {same}",
        f"  Key changed (other train matrix, seed or code version): {changed_inputs}",
        f"  Same key but different bytes (NOT deterministic): {changed_bytes}",
        f"  New files: {new}",
    ]
    if changed_bytes:
        lines.append("  WARNING: a rebuild with identical inputs changed a mask.")
    return lines


def pc1_cross_check(folds: pd.DataFrame, dominant_axis_table: str | None) -> list[str]:
    """PC1 share of the resid variant against the dominant-axis table (outer folds)."""
    if (
        "pc1_explained_variance" not in folds
        or folds["pc1_explained_variance"].isna().all()
    ):
        return ["  resid variant not built: no PC1 to compare."]
    if not dominant_axis_table or not Path(dominant_axis_table).exists():
        return ["  Dominant-axis table absent: cross-check skipped."]
    da = pd.read_csv(dominant_axis_table, usecols=["rep", "outer_fold", "var_pc1"])
    da = da.groupby(["rep", "outer_fold"], as_index=False)["var_pc1"].first()
    outer = folds[folds["level"] == "outer"][
        ["rep", "outer_fold", "pc1_explained_variance"]
    ]
    merged = outer.merge(da, on=["rep", "outer_fold"], how="inner")
    if merged.empty:
        return ["  No outer fold in common with the dominant-axis table."]
    diff = (merged["pc1_explained_variance"] - merged["var_pc1"]).abs()
    return [
        f"  Outer folds compared: {len(merged)}; max |PC1 share − dominant-axis "
        f"var_pc1| = {diff.max():.2e} (PC1 share {_stat(merged['var_pc1'])})"
    ]


def format_log(
    *,
    cfg: DictConfig,
    table: pd.DataFrame,
    folds: pd.DataFrame,
    layout: ExpertLayout,
    expert_summary: Mapping[str, float],
    input_sha256: str,
    determinism: Sequence[str],
    pc1_lines: Sequence[str],
    wall_seconds: float,
    n_workers: int,
    outputs: Mapping[str, str],
) -> str:
    """The run log (aggregates only)."""
    cx = cfg.coexpression
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "Co-expression masks (ADR-0021 § 4), outcome-free",
        f"Run: {now}; git HEAD {_resolve_git_sha()}",
        f"Config: versions 1–{int(cx.n_versions)}, variants {list(cx.variants)}, "
        f"reps {list(cx.reps)}, levels {list(cx.levels)}, base seed {int(cfg.seed)}",
        f"Workers: {n_workers} × {int(cx.blas_threads_per_worker)} BLAS thread(s); "
        f"wall {wall_seconds:.1f} s",
        f"numpy {np.__version__}, scipy {scipy.__version__}; COEXP_VERSION "
        f"{COEXP_VERSION}; fold PIPELINE_VERSION {PIPELINE_VERSION}",
        "",
        "1. Inputs",
        f"  Expert mask {cx.expert_mask}: sha256 {layout.source_sha256} (manifest OK)",
        f"  Layout: {layout.n_rows} proteins, {layout.n_assigned} assigned, "
        f"{layout.unassigned.size} in the dense block (= unassigned_rows.npy), "
        f"K = {layout.K}, sizes {int(layout.sizes.min())}–{int(layout.sizes.max())} "
        f"(median {float(np.median(layout.sizes)):.0f}); layout sha256 {layout.sha256}",
        f"  Fold pipeline input fingerprint: {input_sha256}",
        f"  Folds: {len(folds)} ({int((folds['level'] == 'outer').sum())} outer, "
        f"{int((folds['level'] == 'inner').sum())} inner); fold cache hits "
        f"{int(folds['fold_cache_hit'].sum())}",
        "  Train rows: outer "
        f"{_stat(folds.loc[folds['level'] == 'outer', 'n_train'], '.0f')}; "
        f"inner {_stat(folds.loc[folds['level'] == 'inner', 'n_train'], '.0f')}",
        f"  Assigned proteins constant on a train fold (never seeds): total "
        f"{int(folds['n_constant'].sum())}",
        "",
        "2. Checks (every mask)",
    ]
    for variant in VARIANTS:
        part = table[table["variant"] == variant]
        if part.empty:
            continue
        checks = ", ".join(
            (
                f"{name} n/a (a partition: sizes set by the tree)"
                if name == "sizes_match" and variant not in SIZED_VARIANTS
                else f"{name} {int(part[name].sum())}/{len(part)}"
            )
            for name in _CHECKS
        )
        lines.append(f"  {variant}: {len(part)} masks; {checks}")
    sized = table[table["variant"].isin(SIZED_VARIANTS)]
    built = table[table["variant"] != "expert"]
    all_ok = (
        bool(sized["sizes_match"].all())
        and bool(built["dense_block_zero"].all())
        and bool(built["assigned_only"].all())
    )
    lines.append(
        "  Module sizes equal the expert node sizes and the dense block is the "
        f"same {layout.unassigned.size} proteins in every mask: "
        f"{'MATCH' if all_ok else 'DIFF'}"
    )
    lines += [
        "",
        "3. Coverage and overlap (share of the assigned proteins in a module)",
    ]
    lines.append(
        "  expert: coverage 1.0000, mean Jaccard "
        f"{expert_summary['mean_jaccard']:.4f}, "
        f"max {expert_summary['max_jaccard']:.4f}, pairs > "
        f"{float(cx.jaccard_threshold)}: {int(expert_summary['n_pairs_jaccard_gt'])}, "
        f"memberships median {expert_summary['memberships_median']:.0f}"
    )
    for variant in VARIANTS:
        part = table[table["variant"] == variant]
        if part.empty:
            continue
        lines.append(f"  {variant}:")
        for level in ("outer", "inner"):
            sub = part[part["level"] == level]
            if not sub.empty:
                lines.append(f"    coverage ({level}): {_stat(sub['coverage'])}")
        if variant == "primary":
            tuning = part[part["version"] == TUNING_VERSION]
            lines.append(
                f"    coverage (version {TUNING_VERSION}): {_stat(tuning['coverage'])}"
            )
        lines += [
            f"    covered proteins: {_stat(part['n_covered'], '.0f')}",
            f"    mean Jaccard: {_stat(part['mean_jaccard'])}",
            f"    max Jaccard: {_stat(part['max_jaccard'])}",
            f"    pairs with Jaccard > {float(cx.jaccard_threshold)}: "
            f"{_stat(part['n_pairs_jaccard_gt'], '.0f')}",
            f"    duplicate modules: total {int(part['n_duplicate_modules'].sum())}",
            f"    memberships per covered protein, median: "
            f"{_stat(part['memberships_median'], '.0f')}; max: "
            f"{_stat(part['memberships_max'], '.0f')}",
            f"    best Jaccard with an expert node, median per mask: "
            f"{_stat(part['expert_best_jaccard_q50'])}",
        ]
        if variant == "hclust":
            lines += [
                f"    clusters found: {_stat(part['K'], '.0f')}",
                f"    singletons: {_stat(part['singletons'], '.0f')}",
                f"    largest cluster: {_stat(part['size_max'], '.0f')}",
                f"    median cluster size: {_stat(part['size_median'], '.0f')}",
            ]
    lines += ["", "4. Versions of one fold (share of connections two versions share)"]
    for variant in SIZED_VARIANTS:
        col = f"shared_{variant}_mean"
        if col in folds:
            lines.append(f"  {variant}: mean over pairs {_stat(folds[col])}")
    lines += [
        "",
        "5. Coherence on the outer train folds (median node coherence per mask)",
    ]
    outer = table[table["level"] == "outer"]
    if "coherence_q50" in outer:
        for variant in ("expert", *VARIANTS):
            sub = outer[outer["variant"] == variant]
            if not sub.empty:
                lines.append(f"  {variant}: {_stat(sub['coherence_q50'], '.3f')}")
    else:
        lines.append("  Not computed.")
    lines += [
        "",
        "6. PC1 removed by the resid variant (outcome-free cross-check)",
        *pc1_lines,
    ]
    lines += ["", "7. Determinism against the previous manifest", *determinism]
    lines += [
        "",
        "8. Timing (seconds per fold)",
        f"  preprocessing (fold cache): {_stat(folds['seconds_preprocess'], '.1f')}",
        f"  build: {_stat(folds['seconds_build'], '.1f')}",
        f"  total (build, write, summaries): {_stat(folds['seconds_total'], '.1f')}",
    ]
    for col in sorted(
        c
        for c in folds.columns
        if c.startswith("seconds_")
        and c not in ("seconds_preprocess", "seconds_build", "seconds_total")
    ):
        lines.append(f"  {col[len('seconds_'):]}: {_stat(folds[col], '.2f')}")
    lines += ["", "9. Outputs"]
    lines += [f"  {name}: {value}" for name, value in outputs.items()]
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------


def _fold_order(spec: FoldSpec) -> tuple[int, int, int]:
    return (spec.rep, spec.outer, -1 if spec.inner is None else spec.inner)


def run(cfg: DictConfig) -> pd.DataFrame:
    """Build the co-expression masks of every requested fold and log them.

    Args:
        cfg: The composed ``coexpression_masks`` config.

    Returns:
        The summary table written to ``coexpression.table``.
    """
    set_all_seeds(int(cfg.seed))
    cx = cfg.coexpression
    outputs = cfg.data.outputs
    if int(cx.n_versions) < 1 or int(cx.n_versions) > 99:
        raise ValueError(f"n_versions must lie in [1, 99]; got {cx.n_versions}.")
    if int(cx.n_versions) != N_VERSIONS:
        logger.warning(
            "n_versions = %d differs from the design's %d.",
            int(cx.n_versions),
            N_VERSIONS,
        )
    variants = tuple(str(v) for v in cx.variants)
    splits_by_rep = load_repeated_splits(cfg)
    reps = [int(r) for r in cx.reps]
    missing = sorted(set(reps) - set(splits_by_rep))
    if missing:
        raise ValueError(f"Repetitions {missing} have no split file.")
    chosen = {rep: splits_by_rep[rep] for rep in reps}
    specs: list[FoldSpec] = []
    for level in cx.levels:
        specs.extend(iter_folds(chosen, str(level)))
    specs.sort(key=_fold_order)
    if cx.max_folds is not None:
        specs = specs[: int(cx.max_folds)]
        logger.warning("Smoke run: only the first %d folds.", len(specs))

    layout = read_expert_layout(Path(str(cx.masks_dir)), str(cx.expert_mask))
    inputs = read_fold_inputs(
        Path(str(outputs.somascan_log2_parquet)),
        Path(str(outputs.batch_metadata_parquet)),
    )
    if inputs.X_log2.shape[1] != layout.n_rows:
        raise ValueError(
            f"The proteome has {inputs.X_log2.shape[1]} columns; the mask has "
            f"{layout.n_rows} rows."
        )
    cache_dir = Path(str(cx.cache_dir))
    previous = read_manifest(cache_dir)
    coherence_levels = {str(level) for level in cx.coherence_levels}
    jobs = [Job(spec=spec, coherence=spec.level in coherence_levels) for spec in specs]
    settings = WorkerSettings(
        log2_path=str(outputs.somascan_log2_parquet),
        batch_path=str(outputs.batch_metadata_parquet),
        masks_dir=str(cx.masks_dir),
        expert_mask=str(cx.expert_mask),
        layout_sha256=layout.sha256,
        cache_dir=str(cache_dir),
        fold_cache_root=str(fold_cache_root(cfg)) if bool(cx.use_fold_cache) else None,
        base_seed=int(cfg.seed),
        versions=tuple(range(1, int(cx.n_versions) + 1)),
        variants=variants,
        jaccard_threshold=float(cx.jaccard_threshold),
    )
    n_workers = max(1, min(int(cx.n_workers), len(jobs)))
    logger.info(
        "Co-expression masks — %d folds, %d worker(s); variants %s, %d versions.",
        len(jobs),
        n_workers,
        list(variants),
        int(cx.n_versions),
    )

    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def _collect(it: Iterator[dict[str, Any]]) -> None:
        for i, res in enumerate(it, start=1):
            results.append(res)
            fold = res["fold"]
            logger.info(
                "[%d/%d] rep %d outer %d inner %s: %.1f s",
                i,
                len(jobs),
                fold["rep"],
                fold["outer_fold"],
                "-" if fold["inner_fold"] is None else fold["inner_fold"],
                fold["seconds_total"],
            )

    if n_workers == 1:
        _init_worker(settings)
        _collect(map(_run_job, jobs))
    else:
        with (
            _blas_threads(int(cx.blas_threads_per_worker)),
            ProcessPoolExecutor(
                max_workers=n_workers, initializer=_init_worker, initargs=(settings,)
            ) as pool,
        ):
            _collect(pool.map(_run_job, jobs))
    wall_seconds = time.perf_counter() - t_start

    manifest_rows = [row for res in results for row in res["manifest"]]
    manifest = write_manifest(manifest_rows, cache_dir, merge=True)
    table = build_table([row for res in results for row in res["summary"]])
    folds = pd.DataFrame([res["fold"] for res in results])
    expert_summary = module_summary(
        sparse.load_npz(Path(str(cx.masks_dir)) / f"{cx.expert_mask}.npz"),
        layout.n_assigned,
        float(cx.jaccard_threshold),
    )

    table_path = Path(str(cx.table))
    ensure_dir(table_path.parent)
    table.to_csv(table_path, index=False, float_format="%.6f", lineterminator="\n")
    tex_path = Path(str(cx.summary_tex))
    tex_path.write_text(
        summary_tex(table, expert_summary), encoding="utf-8", newline="\n"
    )
    dominant = cx.get("dominant_axis_table")
    log_path = Path(str(cx.log))
    ensure_dir(log_path.parent)
    log_path.write_text(
        format_log(
            cfg=cfg,
            table=table,
            folds=folds,
            layout=layout,
            expert_summary=expert_summary,
            input_sha256=inputs.input_sha256,
            determinism=determinism_lines(previous, manifest_rows),
            pc1_lines=pc1_cross_check(
                folds, None if dominant is None else str(dominant)
            ),
            wall_seconds=wall_seconds,
            n_workers=n_workers,
            outputs={
                "masks": f"{len(manifest_rows)} files in {cache_dir}",
                "manifest": f"{cache_dir / MANIFEST_NAME} ({len(manifest)} rows, "
                f"sha256 {sha256_file(cache_dir / MANIFEST_NAME)})",
                "table": f"{table_path} ({len(table)} rows, sha256 "
                f"{sha256_file(table_path)})",
                "summary_tex": f"{tex_path} (sha256 {sha256_file(tex_path)})",
            },
        ),
        encoding="utf-8",
        newline="\n",
    )
    logger.info(
        "Wrote %d masks, %s (%d rows) and %s in %.0f s.",
        len(manifest_rows),
        table_path,
        len(table),
        log_path,
        wall_seconds,
    )
    return table


@hydra.main(
    version_base=None, config_path="../configs", config_name="coexpression_masks"
)
def main(cfg: DictConfig) -> None:
    """Hydra entry point."""
    run(cfg)


if __name__ == "__main__":
    main()
