"""Entry point: dominant-axis diagnostic (outcome-free, pre-G0).

Reads the composition config ``configs/dominant_axis.yaml`` (base + ADNI data)
and, for each of the 25 outer training folds of the repeated nested CV
(ADR-0024, sha256-checked), runs the shared fold pipeline
(:func:`tfm.data.fold_pipeline.fold_matrices`: ComBat → train median → train
z-score) and :func:`tfm.evaluation.dominant_axis.fold_dominant_axis` on the
train rows only:

* variance share of PC1 … PC5;
* |corr(PC1, log total tau)| and |corr(PC1, log pTau181)| (CSF Elecsys);
* quartiles of the node–PC1 |corr| (node score = mean z-score of its
  proteins) and of node coherence (variance share of the node's own PC1) for
  the expert mask and for each of the 5 permuted masks, plus the 5 pooled.

On one fold (repetition 1, outer fold 0) it also computes the node–PC1 |corr|
of all 999 permuted masks, a reference for how much the 5-mask quartiles move
with the masks drawn.

Inputs read: ``somascan_log2.parquet`` and ``batch_metadata.parquet`` (fold
pipeline), the split files, the mask files (sha256 against the mask
manifest) and the columns ``RID``, ``ttau`` and ``ptau181`` of
``covariates_baseline.parquet``. No outcome is read (test
``test_dominant_axis_reads_no_outcome``).

Outputs (aggregates only, no RIDs):

* ``reports/tables/dominant_axis.csv``: one row per (fold, mask group);
* ``reports/tables/dominant_axis_perm_reference.csv``: node–PC1 quartiles of
  the expert mask and of every reference permuted mask on the reference fold;
* ``reports/logs/dominant_axis.txt``: the comparison with the reference
  values of the config, the spread over the 25 folds and the reference block;
* ``reports/figures/stage3_dominant_axis_v1.pdf``.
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
from pathlib import Path
from typing import Any

import hydra
import matplotlib

matplotlib.use("Agg")  # noqa: E402 — headless backend before pyplot import.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from tfm.data.fold_pipeline import (  # noqa: E402
    PIPELINE_VERSION,
    FoldSpec,
    fold_matrices,
    iter_folds,
    read_fold_inputs,
)
from tfm.data.masks import sha256_file  # noqa: E402
from tfm.data.repeated_splits import load_repeated_splits  # noqa: E402
from tfm.evaluation.dominant_axis import (  # noqa: E402
    FoldDiagnostic,
    diagnostic_rows,
    fold_dominant_axis,
    log_biomarkers_for,
    node_coherence,
    node_pc1_abs_corr,
    principal_axes,
    read_csf_biomarkers,
    summarize_nodes,
)
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
# Grid on which the ECDF band of the reference masks is evaluated (figure).
_ECDF_GRID = np.linspace(0.0, 1.0, 201)
# Figure colours: categorical slots 1 and 2 of the reference palette (validated
# as a pair: CVD ΔE 24.7, normal-vision ΔE 33.6), ink and hairline greys.
_EXPERT_COLOR = "#2a78d6"
_PERM_COLOR = "#eb6834"
_BAND_COLOR = "#c3c2b7"
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_MUTED = "#898781"
_GRID = "#e1e0d9"


# -----------------------------------------------------------------------------
# Inputs.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskSet:
    """Mask files used by the run, all sha256-checked against the manifest."""

    expert: str
    controls: tuple[str, ...]
    reference: tuple[str, ...]
    sha256: dict[str, str]


def _reference_names(cfg_da: DictConfig) -> tuple[str, ...]:
    ref = cfg_da.reference
    n = int(ref.n_masks)
    return tuple(f"{ref.prefix}_s{k:04d}" for k in range(1, n + 1))


def check_masks(cfg_da: DictConfig, n_proteins: int) -> MaskSet:
    """Check every mask the run uses against ``manifest.csv`` and the proteome.

    Raises:
        FileNotFoundError: If a mask file or the manifest is missing.
        ValueError: If a sha256 differs from the manifest, a mask does not have
            one row per proteome column, or the expert mask's empty rows differ
            from ``unassigned_rows.npy``.
    """
    masks_dir = Path(str(cfg_da.masks_dir))
    manifest = pd.read_csv(masks_dir / "manifest.csv").set_index("file")
    expert = str(cfg_da.expert_mask)
    controls = tuple(str(m) for m in cfg_da.control_masks)
    reference = _reference_names(cfg_da)
    sha: dict[str, str] = {}
    for name in dict.fromkeys((expert, *controls, *reference)):
        path = masks_dir / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Mask {name!r} not found at {path}.")
        if f"{name}.npz" not in manifest.index:
            raise ValueError(f"Mask {name!r} is not in {masks_dir / 'manifest.csv'}.")
        digest = sha256_file(path)
        if digest != str(manifest.loc[f"{name}.npz", "sha256"]):
            raise ValueError(f"Mask {name!r}: sha256 differs from the manifest.")
        sha[name] = digest
    M = sp.load_npz(masks_dir / f"{expert}.npz")
    if M.shape[0] != n_proteins:
        raise ValueError(
            f"Mask {expert!r} has {M.shape[0]} rows; the proteome has {n_proteins}."
        )
    empty = np.flatnonzero(np.asarray(M.sum(axis=1)).ravel() == 0)
    unassigned = np.sort(np.load(masks_dir / "unassigned_rows.npy"))
    if not np.array_equal(empty, unassigned):
        raise ValueError(
            f"Expert mask: {empty.size} empty rows vs {unassigned.size} in "
            "unassigned_rows.npy; the masks do not match this proteome."
        )
    return MaskSet(expert=expert, controls=controls, reference=reference, sha256=sha)


# -----------------------------------------------------------------------------
# Workers.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerSettings:
    log2_path: str
    batch_path: str
    masks_dir: str
    mask_names: tuple[str, ...]
    biomarkers: pd.DataFrame
    n_components: int


@dataclass(frozen=True)
class Job:
    spec: FoldSpec
    reference: tuple[str, ...]
    expert: str
    controls: tuple[str, ...]
    group_size: int
    n_coherence_masks: int
    threshold: float


_WORKER: dict[str, Any] = {}


def _init_worker(settings: WorkerSettings) -> None:
    """Load the proteome, plates and masks once per worker process."""
    _WORKER["inputs"] = read_fold_inputs(
        Path(settings.log2_path), Path(settings.batch_path)
    )
    _WORKER["masks"] = {
        name: sp.load_npz(Path(settings.masks_dir) / f"{name}.npz")
        for name in settings.mask_names
    }
    _WORKER["settings"] = settings


def _ecdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(values), grid, side="right") / values.size


def _prefixed(stats: Mapping[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{k}": v for k, v in stats.items()}


def _pooled_groups(
    values: np.ndarray, group_size: int, threshold: float | None
) -> pd.DataFrame:
    """Quartiles of disjoint groups of consecutive masks, nodes pooled."""
    n_groups = values.shape[0] // group_size
    return pd.DataFrame(
        [
            summarize_nodes(
                values[g * group_size : (g + 1) * group_size].ravel(), threshold
            )
            for g in range(n_groups)
        ]
    )


def _reference_block(
    X_train: np.ndarray,
    pc1_scores: np.ndarray,
    diag: FoldDiagnostic,
    job: Job,
    masks_dir: Path,
) -> dict[str, Any]:
    """Node–PC1 |corr| (and coherence) of the reference permuted masks."""
    expert_corr = diag.node_pc1[job.expert]
    rows: list[dict[str, Any]] = [
        {"mask": job.expert, "kind": "expert"}
        | _prefixed(summarize_nodes(expert_corr, job.threshold), "node_pc1")
        | _prefixed(summarize_nodes(diag.coherence[job.expert]), "coherence")
    ]
    n_coh = min(job.n_coherence_masks, len(job.reference))
    corr = np.empty((len(job.reference), expert_corr.size), dtype=np.float64)
    coh = np.empty((n_coh, expert_corr.size), dtype=np.float64)
    for i, name in enumerate(job.reference):
        M = sp.load_npz(masks_dir / f"{name}.npz")
        corr[i] = node_pc1_abs_corr(X_train, M, pc1_scores)
        row = {"mask": name, "kind": "permuted"} | _prefixed(
            summarize_nodes(corr[i], job.threshold), "node_pc1"
        )
        if i < n_coh:
            coh[i] = node_coherence(X_train, M)
            row |= _prefixed(summarize_nodes(coh[i]), "coherence")
        rows.append(row)
    ecdfs = np.stack([_ecdf(c, _ECDF_GRID) for c in corr])
    return {
        "rows": rows,
        "groups": _pooled_groups(corr, job.group_size, job.threshold),
        "pooled": summarize_nodes(corr.ravel(), job.threshold),
        "coherence_groups": (
            _pooled_groups(coh, job.group_size, None) if n_coh else None
        ),
        "coherence_pooled": summarize_nodes(coh.ravel()) if n_coh else None,
        "ecdf_band": np.percentile(ecdfs, [2.5, 97.5], axis=0),
    }


def _run_job(job: Job) -> dict[str, Any]:
    """Run the diagnostic on one outer training fold (aggregates only)."""
    settings: WorkerSettings = _WORKER["settings"]
    masks: Mapping[str, Any] = _WORKER["masks"]
    t0 = time.perf_counter()
    fm = fold_matrices(_WORKER["inputs"], job.spec)
    t_pre = time.perf_counter() - t0
    log_bio = log_biomarkers_for(fm.X_train.index.tolist(), settings.biomarkers)
    diag = fold_dominant_axis(
        fm.X_train,
        log_bio,
        {name: masks[name] for name in (job.expert, *job.controls)},
        n_components=settings.n_components,
    )
    out: dict[str, Any] = {
        "rep": job.spec.rep,
        "outer": job.spec.outer,
        "diag": diag,
        "reference": None,
    }
    if job.reference:
        X = fm.X_train.to_numpy(dtype=np.float64)
        axes = principal_axes(X, 1)
        out["reference"] = _reference_block(
            X, axes.pc1_scores, diag, job, Path(settings.masks_dir)
        )
    out["seconds_preprocess"] = t_pre
    out["seconds_total"] = time.perf_counter() - t0
    return out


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
# Table and log.
# -----------------------------------------------------------------------------


def build_table(
    results: Sequence[Mapping[str, Any]],
    expert: str,
    controls: Sequence[str],
    pooled_label: str,
    threshold: float,
) -> pd.DataFrame:
    """One row per (fold, mask group): expert, each control, controls pooled."""
    groups: dict[str, list[str]] = {expert: [expert]}
    groups |= {name: [name] for name in controls}
    groups[pooled_label] = list(controls)
    rows: list[dict[str, Any]] = []
    for res in results:
        diag: FoldDiagnostic = res["diag"]
        for row in diagnostic_rows(diag, groups, threshold=threshold):
            rows.append({"rep": res["rep"], "outer_fold": res["outer"], **row})
    table = pd.DataFrame(rows)
    order = {label: i for i, label in enumerate(groups)}
    table["_order"] = table["mask"].map(order)
    table = table.sort_values(["rep", "outer_fold", "_order"]).drop(columns="_order")
    lead = ["rep", "outer_fold", "mask", "n_masks", "n_train", "n_nodes"]
    return table[lead + [c for c in table.columns if c not in lead]].reset_index(
        drop=True
    )


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _match(found: float, expected: float, decimals: int) -> str:
    return "MATCH" if round(found, decimals) == round(expected, decimals) else "DIFF"


def dod_lines(table: pd.DataFrame, cfg_da: DictConfig) -> list[str]:
    """Comparison with the reference values of the config (``design`` block)."""
    d = cfg_da.design
    fold = table[(table["rep"] == int(d.rep)) & (table["outer_fold"] == int(d.outer))]
    if fold.empty:
        return [f"Reference fold (repetition {d.rep}, outer {d.outer}) not run."]
    expert = fold[fold["mask"] == str(cfg_da.expert_mask)].iloc[0]
    pooled = fold[fold["mask"] == str(cfg_da.pooled_label)].iloc[0]
    lines = [
        f"Check — repetition {d.rep}, outer fold {d.outer} (train, n = "
        f"{int(expert['n_train'])}) against the reference values of the config:",
        f"  {'quantity':<44}{'found':>10}{'design':>10}  check",
    ]
    for k, expected in enumerate(d.var_pc, start=1):
        found = 100.0 * float(expert[f"var_pc{k}"])
        lines.append(
            f"  {f'variance PC{k} (%)':<44}{found:>10.2f}{100 * expected:>10.1f}  "
            + _match(found, 100.0 * float(expected), 1)
        )
    for col in ("abs_r_log_ttau", "abs_r_log_ptau181"):
        found = float(expert[col])
        expected = float(d[col])
        lines.append(
            f"  {col:<44}{found:>10.3f}{expected:>10.2f}  " + _match(found, expected, 2)
        )
    for label, row, ref in (
        ("expert", expert, d.expert),
        (f"permuted ({int(pooled['n_masks'])} pooled)", pooled, d.permuted),
    ):
        for q, expected in zip(("q25", "q50", "q75"), ref.node_pc1, strict=True):
            found = float(row[f"node_pc1_{q}"])
            lines.append(
                f"  {f'{label}: node–PC1 |corr| {q}':<44}{found:>10.3f}"
                f"{float(expected):>10.2f}  " + _match(found, float(expected), 2)
            )
        found = float(row["node_pc1_frac_gt"])
        lines.append(
            f"  {f'{label}: nodes with |corr| > {cfg_da.node_corr_threshold}':<44}"
            f"{found:>10.3f}{float(ref.node_pc1_frac_gt):>10.2f}  "
            + _match(found, float(ref.node_pc1_frac_gt), 2)
        )
        for q, expected in zip(("q25", "q50", "q75"), ref.coherence, strict=True):
            found = float(row[f"coherence_{q}"])
            lines.append(
                f"  {f'{label}: coherence {q}':<44}{found:>10.3f}"
                f"{float(expected):>10.2f}  " + _match(found, float(expected), 2)
            )
    n_diff = sum(line.endswith("DIFF") for line in lines)
    lines.append(
        f"  {len(lines) - 2 - n_diff} MATCH, {n_diff} DIFF (variance at 0.1 points, "
        "the rest at 2 decimals)."
    )
    return lines


def spread_lines(table: pd.DataFrame, cfg_da: DictConfig) -> list[str]:
    """Median and range over the folds, and how often expert < permuted."""
    expert_label = str(cfg_da.expert_mask)
    pooled_label = str(cfg_da.pooled_label)
    expert = table[table["mask"] == expert_label].set_index(["rep", "outer_fold"])
    pooled = table[table["mask"] == pooled_label].set_index(["rep", "outer_fold"])
    n = len(expert)

    def rng(s: pd.Series, scale: float = 1.0, fmt: str = ".3f") -> str:
        s = scale * s
        return f"median {s.median():{fmt}} (range {s.min():{fmt}}–{s.max():{fmt}})"

    lines = [f"Spread over the {n} outer training folds:"]
    for k in range(1, int(cfg_da.n_components) + 1):
        lines.append(
            f"  variance PC{k} (%)      : " + rng(expert[f"var_pc{k}"], 100.0, ".2f")
        )
    for b in cfg_da.biomarkers:
        lines.append(f"  |r| PC1–log {b:<9}: " + rng(expert[f"abs_r_log_{b}"]))
    for label, frame in ((expert_label, expert), (pooled_label, pooled)):
        lines.append(f"  {label}:")
        for col in (
            "node_pc1_q25",
            "node_pc1_q50",
            "node_pc1_q75",
            "node_pc1_frac_gt",
            "coherence_q25",
            "coherence_q50",
            "coherence_q75",
        ):
            lines.append(f"    {col:<17}: " + rng(frame[col]))
    lo = int((expert["node_pc1_q50"] < pooled["node_pc1_q50"]).sum())
    hi = int((expert["coherence_q50"] > pooled["coherence_q50"]).sum())
    controls = table[table["mask"].isin([str(m) for m in cfg_da.control_masks])]
    below_all = int(
        (
            expert["node_pc1_q50"]
            < controls.groupby(["rep", "outer_fold"])["node_pc1_q50"].min()
        ).sum()
    )
    lines += [
        f"  Folds where the expert median node–PC1 |corr| is below the pooled "
        f"permuted median: {lo} of {n}; below the median of every one of the "
        f"{len(cfg_da.control_masks)} permuted masks: {below_all} of {n}.",
        f"  Folds where the expert median coherence is above the pooled permuted "
        f"median: {hi} of {n}.",
    ]
    return lines


def _pct(s: pd.Series) -> str:
    q = np.percentile(s.dropna().to_numpy(), [2.5, 50.0, 97.5])
    return f"{q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}"


def _reference_measure_lines(
    measure: str,
    per_mask: pd.DataFrame,
    groups: pd.DataFrame,
    pooled: Mapping[str, float],
    design_q: Sequence[float],
    cfg_da: DictConfig,
    with_share: bool,
) -> list[str]:
    """Spread of one node measure over the reference masks."""
    r = cfg_da.reference
    thr = cfg_da.node_corr_threshold
    n = int(per_mask[f"{measure}_q50"].notna().sum())
    share = (
        f";  share > {thr}: {_pct(per_mask[f'{measure}_frac_gt'])}"
        if with_share
        else ""
    )
    gshare = f";  share > {thr}: {_pct(groups['frac_gt'])}" if with_share else ""
    pshare = f", share > {thr} {pooled['frac_gt']:.3f}" if with_share else ""
    first = groups.iloc[0]
    rank = int((groups["q25"] < first["q25"]).sum())
    first_names = [f"{r.prefix}_s{k:04d}" for k in range(1, int(r.group_size) + 1)]
    in_table = (
        ", the table's pooled row"
        if [str(m) for m in cfg_da.control_masks] == first_names
        else ""
    )
    at_design = int(
        (
            (groups["q25"].round(2) == round(float(design_q[0]), 2))
            & (groups["q50"].round(2) == round(float(design_q[1]), 2))
            & (groups["q75"].round(2) == round(float(design_q[2]), 2))
        ).sum()
    )
    design_txt = ", ".join(f"{float(v):.2f}" for v in design_q)
    return [
        f"  {measure}: {n} masks ({r.prefix}_s0001 … {r.prefix}_s{n:04d}); "
        "percentiles 2.5 / 50 / 97.5 across masks of each mask's own quartiles:",
        f"    q25 {_pct(per_mask[f'{measure}_q25'])};  q50 "
        f"{_pct(per_mask[f'{measure}_q50'])};  q75 "
        f"{_pct(per_mask[f'{measure}_q75'])}{share}",
        f"    {len(groups)} disjoint groups of {r.group_size} consecutive masks, "
        "pooled as in the table (percentiles 2.5 / 50 / 97.5 across groups):",
        f"    q25 {_pct(groups['q25'])};  q50 {_pct(groups['q50'])};  q75 "
        f"{_pct(groups['q75'])}{gshare}",
        f"    first group ({r.prefix}_s0001 … {r.prefix}_s{int(r.group_size):04d}"
        f"{in_table}): q25 {first['q25']:.3f}, q50 {first['q50']:.3f}, "
        f"q75 {first['q75']:.3f}; {rank} of {len(groups)} groups have a lower q25. "
        f"Groups equal to the design's {design_txt} at 2 decimals: {at_design} of "
        f"{len(groups)}.",
        f"    all {n} masks pooled: q25 {pooled['q25']:.3f}, q50 "
        f"{pooled['q50']:.3f}, q75 {pooled['q75']:.3f}{pshare}.",
    ]


def reference_lines(ref: Mapping[str, Any] | None, cfg_da: DictConfig) -> list[str]:
    """How much the 5-mask quartiles move with the permuted masks drawn."""
    if ref is None:
        return ["Reference over the permuted masks: off (reference.n_masks = 0)."]
    r = cfg_da.reference
    per = pd.DataFrame(ref["rows"])
    perm = per[per["kind"] == "permuted"]
    expert = per[per["kind"] == "expert"].iloc[0]
    design = cfg_da.design.permuted
    lines = [
        f"Reference — permuted masks {r.prefix}_s0001 … "
        f"{r.prefix}_s{len(perm):04d} on repetition {r.rep}, outer fold {r.outer}:",
    ]
    lines += _reference_measure_lines(
        "node_pc1", perm, ref["groups"], ref["pooled"], design.node_pc1, cfg_da, True
    )
    if ref["coherence_groups"] is not None and len(ref["coherence_groups"]):
        lines += _reference_measure_lines(
            "coherence",
            perm,
            ref["coherence_groups"],
            ref["coherence_pooled"],
            design.coherence,
            cfg_da,
            False,
        )
    else:
        lines.append("  coherence: not computed (reference.n_coherence_masks = 0).")
    e_corr = float(expert["node_pc1_q50"])
    e_coh = float(expert["coherence_q50"])
    n_coh = int(perm["coherence_q50"].notna().sum()) if "coherence_q50" in perm else 0
    n_higher = int((perm["coherence_q50"] > e_coh).sum()) if n_coh else 0
    lines.append(
        f"  expert mask: node–PC1 q50 {e_corr:.3f}; permuted masks with a lower "
        f"q50: {int((perm['node_pc1_q50'] < e_corr).sum())} of {len(perm)}. "
        f"Coherence q50 {e_coh:.3f}; permuted masks with a higher q50: "
        f"{n_higher} of {n_coh}."
    )
    return lines


def format_log(
    *,
    cfg: DictConfig,
    table: pd.DataFrame,
    reference: Mapping[str, Any] | None,
    masks: MaskSet,
    input_sha256: str,
    timings: pd.DataFrame,
    wall_seconds: float,
    n_workers: int,
) -> str:
    """The run log: provenance, checks, spread over folds, reference, per fold."""
    da = cfg.dominant_axis
    lines = [
        "Dominant-axis diagnostic (outcome-free, pre-G0)",
        "===========================================================",
        "",
        f"Run date (UTC)     : {datetime.now(tz=UTC).isoformat()}",
        f"Git SHA (HEAD)     : {_resolve_git_sha()}",
        f"Global seed        : {int(cfg.seed)}",
        f"Fold pipeline      : version {PIPELINE_VERSION} (ComBat → train median → "
        "train z-score, ddof = 0); train rows only",
        f"Input fingerprint  : {input_sha256}",
        f"Biomarkers         : {list(da.biomarkers)} from "
        f"{Path(str(cfg.data.outputs.covariates_parquet)).name} (columns RID + "
        "biomarkers only; natural log; Pearson |r|)",
        f"Masks              : {masks.expert} ({masks.sha256[masks.expert][:12]}…) and "
        f"{len(masks.controls)} controls {masks.controls[0]} … {masks.controls[-1]}; "
        f"{len(masks.reference)} reference masks; all sha256 equal to the manifest",
        f"Workers            : {n_workers} × {int(da.blas_threads_per_worker)} BLAS "
        "thread(s)",
        f"Wall time          : {wall_seconds:.0f} s for {len(timings)} folds "
        f"(preprocessing median {timings['seconds_preprocess'].median():.1f} s, "
        f"fold total median {timings['seconds_total'].median():.1f} s, max "
        f"{timings['seconds_total'].max():.1f} s)",
        "",
        "Definitions: variance share = s_k² / Σ s² of the centered train matrix; "
        "node score = mean z-score of the node's proteins; node–PC1 = |Pearson "
        "corr(node score, PC1 score)|; coherence = σ₁² / Σ σ² of the node's "
        "centered proteins (h_j of the stability analysis). Quartiles "
        "use numpy's linear interpolation; the pooled row pools the nodes of the "
        f"{len(masks.controls)} control masks.",
        "",
    ]
    lines += dod_lines(table, da)
    lines.append("")
    lines += reference_lines(reference, da)
    lines.append("")
    lines += spread_lines(table, da)
    lines.append("")
    pooled = table[table["mask"] == str(da.pooled_label)].set_index(
        ["rep", "outer_fold"]
    )
    expert = table[table["mask"] == str(da.expert_mask)].set_index(
        ["rep", "outer_fold"]
    )
    lines += [
        "Per fold (E = expert, P = permuted pooled; node–PC1 and coherence medians):",
        f"  {'fold':<7}{'PC1%':>7}{'PC2%':>7}{'PC3%':>7}{'PC4%':>7}{'PC5%':>7}"
        f"{'|r|tau':>8}{'|r|pTau':>8}{'E nodePC1':>10}{'P nodePC1':>10}"
        f"{'E coh':>8}{'P coh':>8}",
    ]
    for key, e in expert.iterrows():
        p = pooled.loc[key]
        rep, outer = key
        lines.append(
            f"  r{rep} o{outer:<3}"
            + "".join(f"{100 * e[f'var_pc{k}']:>7.2f}" for k in range(1, 6))
            + f"{e['abs_r_log_ttau']:>8.3f}{e['abs_r_log_ptau181']:>8.3f}"
            f"{e['node_pc1_q50']:>10.3f}{p['node_pc1_q50']:>10.3f}"
            f"{e['coherence_q50']:>8.3f}{p['coherence_q50']:>8.3f}"
        )
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# Figure.
# -----------------------------------------------------------------------------


def _comma(decimals: int) -> FuncFormatter:
    return FuncFormatter(lambda v, _pos: f"{v:.{decimals}f}".replace(".", ","))


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_BAND_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_INK_2, labelsize=7.5, length=3, width=0.6)
    ax.grid(True, axis="y", color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _strip(ax: Any, groups: Sequence[np.ndarray], color: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for i, vals in enumerate(groups):
        x = i + rng.uniform(-0.12, 0.12, size=vals.size)
        ax.scatter(
            x,
            vals,
            s=14,
            color=color,
            alpha=0.75,
            linewidths=0.5,
            edgecolors="white",
            zorder=3,
        )
        med = float(np.median(vals))
        ax.plot(
            [i - 0.25, i + 0.25],
            [med, med],
            color=_INK,
            linewidth=1.4,
            solid_capstyle="round",
            zorder=4,
        )


def _ecdf_line(ax: Any, values: np.ndarray, color: str, label: str) -> None:
    x = np.sort(values)
    y = np.arange(1, x.size + 1) / x.size
    ax.step(x, y, where="post", color=color, linewidth=1.6, label=label, zorder=3)


def draw_figure(
    table: pd.DataFrame,
    diag: FoldDiagnostic,
    reference: Mapping[str, Any] | None,
    cfg_da: DictConfig,
    path: Path,
    seed: int,
) -> None:
    """Four panels: PC variance and |r| over folds; node ECDFs on one fold."""
    expert_label = str(cfg_da.expert_mask)
    controls = [str(m) for m in cfg_da.control_masks]
    expert_rows = table[table["mask"] == expert_label]
    n_folds = len(expert_rows)
    n_comp = int(cfg_da.n_components)
    fig_rep, fig_outer = int(cfg_da.figure_fold.rep), int(cfg_da.figure_fold.outer)
    K = diag.node_pc1[expert_label].size

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), constrained_layout=True)
    (ax_a, ax_b), (ax_c, ax_d) = axes

    var = [100.0 * expert_rows[f"var_pc{k}"].to_numpy() for k in range(1, n_comp + 1)]
    _strip(ax_a, var, _EXPERT_COLOR, seed)
    ax_a.set_xticks(range(n_comp), [f"PC{k}" for k in range(1, n_comp + 1)])
    ax_a.set_ylabel("Varianza explicada (%)", color=_INK_2)
    ax_a.set_ylim(0, None)
    ax_a.yaxis.set_major_locator(MultipleLocator(5))
    ax_a.yaxis.set_major_formatter(_comma(0))
    ax_a.set_title(
        f"a  Varianza de PC1–PC{n_comp} ({n_folds} particiones)",
        loc="left",
        color=_INK,
        fontsize=8.5,
    )

    labels = {"ttau": "log tau total", "ptau181": "log pTau181"}
    bio = [str(b) for b in cfg_da.biomarkers]
    _strip(
        ax_b,
        [expert_rows[f"abs_r_log_{b}"].to_numpy() for b in bio],
        _EXPERT_COLOR,
        seed + 1,
    )
    ax_b.set_xticks(range(len(bio)), [labels.get(b, b) for b in bio])
    ax_b.set_xlim(-0.6, len(bio) - 0.4)
    ax_b.set_ylim(0, 1)
    ax_b.set_ylabel("|r| con PC1", color=_INK_2)
    ax_b.yaxis.set_major_formatter(_comma(1))
    ax_b.set_title(
        f"b  PC1 frente a la tau del LCR ({n_folds} particiones)",
        loc="left",
        color=_INK,
        fontsize=8.5,
    )

    perm_corr = np.concatenate([diag.node_pc1[m] for m in controls])
    perm_coh = np.concatenate([diag.coherence[m] for m in controls])
    perm_label = f"Permutadas ({len(controls)} máscaras)"
    if reference is not None:
        lo, hi = reference["ecdf_band"]
        ax_c.fill_between(
            _ECDF_GRID,
            lo,
            hi,
            step="post",
            color=_BAND_COLOR,
            alpha=0.45,
            linewidth=0,
            label=f"{len(reference['rows']) - 1} permutadas, 2,5–97,5%",
        )
    _ecdf_line(ax_c, diag.node_pc1[expert_label], _EXPERT_COLOR, f"Experta (K = {K})")
    _ecdf_line(ax_c, perm_corr, _PERM_COLOR, perm_label)
    thr = float(cfg_da.node_corr_threshold)
    ax_c.axvline(thr, color=_MUTED, linewidth=0.7, linestyle=(0, (2, 2)), zorder=2)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.set_xlabel("|corr| entre la puntuación del nodo y PC1", color=_INK_2)
    ax_c.set_ylabel("Proporción acumulada de nodos", color=_INK_2)
    ax_c.xaxis.set_major_formatter(_comma(1))
    ax_c.yaxis.set_major_formatter(_comma(1))
    ax_c.legend(loc="upper left", frameon=False, fontsize=7, labelcolor=_INK_2)
    ax_c.set_title(
        f"c  Nodos frente a PC1 (rep. {fig_rep}, partición {fig_outer})",
        loc="left",
        color=_INK,
        fontsize=8.5,
    )

    _ecdf_line(ax_d, diag.coherence[expert_label], _EXPERT_COLOR, f"Experta (K = {K})")
    _ecdf_line(ax_d, perm_coh, _PERM_COLOR, perm_label)
    all_coh = np.concatenate([perm_coh, diag.coherence[expert_label]])
    lo_coh = np.floor(float(all_coh.min()) * 10) / 10
    hi_coh = np.ceil(float(np.percentile(all_coh, 99.5)) * 10) / 10
    ax_d.set_xlim(lo_coh, min(1.0, max(lo_coh + 0.2, hi_coh)))
    ax_d.xaxis.set_major_locator(MultipleLocator(0.1))
    ax_d.set_ylim(0, 1)
    ax_d.set_xlabel("Coherencia del nodo (varianza de su propia PC1)", color=_INK_2)
    ax_d.set_ylabel("Proporción acumulada de nodos", color=_INK_2)
    ax_d.xaxis.set_major_formatter(_comma(1))
    ax_d.yaxis.set_major_formatter(_comma(1))
    ax_d.legend(loc="lower right", frameon=False, fontsize=7, labelcolor=_INK_2)
    ax_d.set_title(
        f"d  Coherencia de los nodos (rep. {fig_rep}, partición " f"{fig_outer})",
        loc="left",
        color=_INK,
        fontsize=8.5,
    )

    for ax in (ax_a, ax_b, ax_c, ax_d):
        _style(ax)
    for ax in (ax_c, ax_d):
        ax.grid(True, axis="x", color=_GRID, linewidth=0.6)
    ensure_dir(path.parent)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------


def run(cfg: DictConfig) -> pd.DataFrame:
    """Run the diagnostic on every outer training fold and write the outputs.

    Args:
        cfg: The composed ``dominant_axis`` config.

    Returns:
        The summary table written to ``dominant_axis.table``.
    """
    set_all_seeds(int(cfg.seed))
    da = cfg.dominant_axis
    outputs = cfg.data.outputs
    splits_by_rep = load_repeated_splits(cfg)
    specs = list(iter_folds(splits_by_rep, "outer"))
    if da.max_folds is not None:
        specs = specs[: int(da.max_folds)]
        logger.warning("Smoke run: only the first %d outer folds.", len(specs))

    inputs = read_fold_inputs(
        Path(str(outputs.somascan_log2_parquet)),
        Path(str(outputs.batch_metadata_parquet)),
    )
    masks = check_masks(da, n_proteins=int(inputs.X_log2.shape[1]))
    biomarkers = read_csf_biomarkers(
        Path(str(outputs.covariates_parquet)), [str(b) for b in da.biomarkers]
    )
    threshold = float(da.node_corr_threshold)
    ref_fold = (int(da.reference.rep), int(da.reference.outer))
    fig_fold = (int(da.figure_fold.rep), int(da.figure_fold.outer))
    jobs = [
        Job(
            spec=spec,
            reference=masks.reference if (spec.rep, spec.outer) == ref_fold else (),
            expert=masks.expert,
            controls=masks.controls,
            group_size=int(da.reference.group_size),
            n_coherence_masks=int(da.reference.n_coherence_masks),
            threshold=threshold,
        )
        for spec in specs
    ]
    settings = WorkerSettings(
        log2_path=str(outputs.somascan_log2_parquet),
        batch_path=str(outputs.batch_metadata_parquet),
        masks_dir=str(da.masks_dir),
        mask_names=(masks.expert, *masks.controls),
        biomarkers=biomarkers,
        n_components=int(da.n_components),
    )
    n_workers = max(1, min(int(da.n_workers), len(jobs)))
    logger.info(
        "Dominant axis — %d outer training folds, %d worker(s); masks %s + %d "
        "controls; %d reference masks on fold %s.",
        len(jobs),
        n_workers,
        masks.expert,
        len(masks.controls),
        len(masks.reference),
        ref_fold,
    )

    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def _collect(it: Iterator[dict[str, Any]]) -> None:
        for i, res in enumerate(it, start=1):
            results.append(res)
            logger.info(
                "[%d/%d] rep %d outer %d: %.1f s",
                i,
                len(jobs),
                res["rep"],
                res["outer"],
                res["seconds_total"],
            )

    if n_workers == 1:
        _init_worker(settings)
        _collect(map(_run_job, jobs))
    else:
        with (
            _blas_threads(int(da.blas_threads_per_worker)),
            ProcessPoolExecutor(
                max_workers=n_workers, initializer=_init_worker, initargs=(settings,)
            ) as pool,
        ):
            _collect(pool.map(_run_job, jobs))
    wall_seconds = time.perf_counter() - t_start

    table = build_table(
        results, masks.expert, masks.controls, str(da.pooled_label), threshold
    )
    reference = next((r["reference"] for r in results if r["reference"]), None)
    fig_diag = next(
        (r["diag"] for r in results if (r["rep"], r["outer"]) == fig_fold), None
    )
    timings = pd.DataFrame(
        [
            {
                "seconds_preprocess": r["seconds_preprocess"],
                "seconds_total": r["seconds_total"],
            }
            for r in results
        ]
    )

    table_path = Path(str(da.table))
    ensure_dir(table_path.parent)
    table.to_csv(table_path, index=False, float_format="%.6f")
    if reference is not None:
        ref_path = Path(str(da.reference_table))
        pd.DataFrame(reference["rows"]).to_csv(
            ref_path, index=False, float_format="%.6f"
        )
    log_path = Path(str(da.log))
    ensure_dir(log_path.parent)
    log_path.write_text(
        format_log(
            cfg=cfg,
            table=table,
            reference=reference,
            masks=masks,
            input_sha256=inputs.input_sha256,
            timings=timings,
            wall_seconds=wall_seconds,
            n_workers=n_workers,
        ),
        encoding="utf-8",
    )
    if fig_diag is not None:
        draw_figure(table, fig_diag, reference, da, Path(str(da.figure)), int(cfg.seed))
    logger.info(
        "Wrote %s (%d rows), %s and %s in %.0f s.",
        table_path,
        len(table),
        log_path,
        da.figure,
        wall_seconds,
    )
    return table


@hydra.main(version_base=None, config_path="../configs", config_name="dominant_axis")
def main(cfg: DictConfig) -> None:
    """Hydra entry point."""
    run(cfg)


if __name__ == "__main__":
    main()
