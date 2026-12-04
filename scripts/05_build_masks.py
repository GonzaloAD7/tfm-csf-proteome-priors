"""Entry point: deduplicated expert mask and control masks.

Reads the composition config ``configs/masks.yaml`` (base + ADNI data + mask
parameters), loads the pathway mask of ``03_map_pathways.py`` and its
metadata, and delegates the
logic to :mod:`tfm.data.masks` (ADR-0020, ADR-0021). Writes, under
``data/processed/masks/``:

* ``expert_tau1.npz`` + ``expert_tau1_nodes.parquet`` — primary expert mask
  (τ = 1, largest first) and its node table with aliases;
* ``expert_tau08.npz``, ``expert_reverse.npz`` (+ node tables) — exploratory;
* ``perm_s0001.npz`` … ``perm_s0999.npz`` — primary control (strata ≥ 200);
* ``perm_strict_sNNNN``, ``perm_uniform_sNNNN``, ``curveball_sNNNN`` (30 each);
* ``unassigned_rows.npy`` — row indices of the proteins without a pathway;
* ``manifest.csv`` — file, kind, seed, K, nnz, sha256 of every file above;

plus the audit ``reports/logs/masks_audit.txt``.

Every mask is a boolean CSR matrix of shape 7,005 × K whose rows follow the
column order of ``somascan_log2.parquet`` (asserted before saving). Only
metadata is read: the SomaScan matrix is opened for its column names, never
its values, so the masks can be built once, outside the folds.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from scipy import sparse

from tfm.data.masks import (
    CurveballLog,
    DedupOrder,
    DedupResult,
    compare_to_reference,
    curveball_randomize,
    dedup_mask,
    degree_strata,
    gram_matrix,
    jaccard_pairs,
    mask_summary,
    permute_mask_within_strata,
    save_mask_npz,
    sha256_file,
)
from tfm.data.pathways import UNASSIGNED_NODE_ID
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


@dataclass
class ControlStats:
    """Per-kind aggregates of the control masks for the audit."""

    kind: str
    n_masks: int
    n_strata: int | None
    stratum_sizes: list[int]
    per_mask: pd.DataFrame
    curveball_logs: list[CurveballLog] = field(default_factory=list)


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


def _resolve_git_sha() -> str:
    """Return the current git commit SHA, or ``"unknown"`` on failure."""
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


def _somascan_column_order(log2_path: Path) -> list[str]:
    """Aptamer columns of the log2 matrix, read from the parquet schema only."""
    schema = pq.read_schema(log2_path)
    pandas_meta = schema.pandas_metadata or {}
    index_cols = {c for c in pandas_meta.get("index_columns", []) if isinstance(c, str)}
    return [name for name in schema.names if name not in index_cols]


def _check_row_order(
    aptamer_meta: pd.DataFrame, log2_path: Path, n_rows: int
) -> list[str]:
    """Assert mask rows = aptamer_meta index = log2 column order; return it."""
    seq_ids = aptamer_meta.index.astype(str).tolist()
    log2_cols = _somascan_column_order(log2_path)
    if len(seq_ids) != n_rows:
        raise ValueError(
            f"aptamer_meta has {len(seq_ids)} rows but the mask has {n_rows}."
        )
    if log2_cols != seq_ids:
        raise ValueError(
            "Row order mismatch: aptamer_meta index (SeqId) differs from the "
            f"column order of {log2_path.name}. Masks would be misaligned."
        )
    return seq_ids


def _dedup_order(value: str) -> DedupOrder:
    """Validate a dedup order read from the config."""
    if value == "largest_first":
        return "largest_first"
    if value == "smallest_first":
        return "smallest_first"
    raise ValueError(f"Unknown dedup order {value!r}.")


def _mask_file(prefix: str, seed: int) -> str:
    """File name of a control mask, e.g. ``perm_s0001.npz``."""
    return f"{prefix}_s{seed:04d}.npz"


def _describe(values: pd.Series) -> str:
    """``mean (sd) [min, max]`` of a series."""
    return (
        f"{values.mean():.4f} (sd {values.std(ddof=1) if len(values) > 1 else 0:.4f})"
        f" [{values.min():.4f}, {values.max():.4f}]"
    )


def _manifest_row(
    path: Path, kind: str, seed: int | None, mask: np.ndarray | None, sha: str
) -> dict[str, Any]:
    """One row of ``manifest.csv``."""
    return {
        "file": path.name,
        "kind": kind,
        "seed": seed,
        "K": None if mask is None else int(mask.shape[1]),
        "nnz": None if mask is None else int(mask.sum()),
        "sha256": sha,
    }


# -----------------------------------------------------------------------------
# Builders.
# -----------------------------------------------------------------------------


def _build_permutations(
    *,
    expert: np.ndarray,
    min_size: int | None,
    seeds: list[int],
    out_dir: Path | None,
    kind: str,
    prefix: str,
    manifest: list[dict[str, Any]],
) -> ControlStats:
    """Generate (and optionally save) row-permuted masks for one stratum rule."""
    degrees = expert.sum(axis=1)
    strata = degree_strata(degrees, min_size)
    expert_gram = gram_matrix(expert)
    rows: list[dict[str, float]] = []
    for seed in seeds:
        permuted = permute_mask_within_strata(
            expert, strata, np.random.default_rng(seed)
        )
        cmp = compare_to_reference(expert, permuted, reference_gram=expert_gram)
        if cmp["gram_equal"] != 1.0:
            raise RuntimeError(f"{kind} seed {seed}: M'ᵀM' != MᵀM.")
        if out_dir is not None:
            path = out_dir / _mask_file(prefix, seed)
            sha = save_mask_npz(path, permuted)
            manifest.append(_manifest_row(path, kind, seed, permuted, sha))
        rows.append({"seed": float(seed), **cmp})
    logger.info(
        "%s: %d masks, %d strata, frac_kept mean %.4f",
        kind,
        len(seeds),
        len(strata),
        float(np.mean([r["frac_kept"] for r in rows])),
    )
    return ControlStats(
        kind=kind,
        n_masks=len(seeds),
        n_strata=len(strata),
        stratum_sizes=[int(s.size) for s in strata],
        per_mask=pd.DataFrame(rows),
    )


def _build_curveball(
    *,
    expert: np.ndarray,
    seeds: list[int],
    n_steps: int,
    log_every: int,
    expert_pairs: np.ndarray,
    jaccard_threshold: float,
    out_dir: Path,
    kind: str,
    prefix: str,
    manifest: list[dict[str, Any]],
) -> ControlStats:
    """Generate and save the Curveball masks."""
    sizes = expert.sum(axis=0)
    degrees = expert.sum(axis=1)
    expert_gram = gram_matrix(expert)
    rows: list[dict[str, float]] = []
    logs: list[CurveballLog] = []
    for seed in seeds:
        randomized, log = curveball_randomize(
            expert, np.random.default_rng(seed), n_steps, log_every=log_every
        )
        if not (
            np.array_equal(randomized.sum(axis=0), sizes)
            and np.array_equal(randomized.sum(axis=1), degrees)
        ):
            raise RuntimeError(f"Curveball seed {seed}: margins not preserved.")
        cmp = compare_to_reference(
            expert, randomized, expert_pairs, reference_gram=expert_gram
        )
        cmp["pairs_surviving"] = float(
            _pairs_above(randomized, expert_pairs, jaccard_threshold)
        )
        cmp["n_pairs_jaccard_gt"] = float(
            len(jaccard_pairs(randomized, jaccard_threshold))
        )
        path = out_dir / _mask_file(prefix, seed)
        sha = save_mask_npz(path, randomized)
        manifest.append(_manifest_row(path, kind, seed, randomized, sha))
        rows.append({"seed": float(seed), **cmp, "n_failed": float(log.n_failed)})
        logs.append(log)
    logger.info(
        "%s: %d masks, frac_kept mean %.4f",
        kind,
        len(seeds),
        float(np.mean([r["frac_kept"] for r in rows])),
    )
    return ControlStats(
        kind=kind,
        n_masks=len(seeds),
        n_strata=None,
        stratum_sizes=[],
        per_mask=pd.DataFrame(rows),
        curveball_logs=logs,
    )


def _pairs_above(mask: np.ndarray, pairs: np.ndarray, threshold: float) -> int:
    """How many of the given node pairs have Jaccard > threshold in ``mask``."""
    if len(pairs) == 0:
        return 0
    m = mask.astype(np.int64)
    inter = np.einsum("ij,ij->j", m[:, pairs[:, 0]], m[:, pairs[:, 1]])
    sizes = m.sum(axis=0)
    union = sizes[pairs[:, 0]] + sizes[pairs[:, 1]] - inter
    return int(np.sum(inter / union > threshold))


# -----------------------------------------------------------------------------
# Checks against the expected values, and audit.
# -----------------------------------------------------------------------------


def _check(
    rows: list[dict[str, str]],
    item: str,
    expected: float,
    observed: float,
    tol: float = 0.0,
) -> None:
    """Append one comparison with an expected value (exact when ``tol == 0``)."""
    ok = abs(observed - expected) <= tol + 1e-12
    if tol == 0:
        status = "MATCH" if ok else "MISMATCH"
        exp_txt = f"{expected:g}"
    else:
        status = "MATCH (within tol)" if ok else "MISMATCH"
        exp_txt = f"{expected:g} ± {tol:g}"
    rows.append(
        {
            "item": item,
            "expected": exp_txt,
            "observed": f"{observed:.6g}",
            "status": status,
        }
    )
    if not ok:
        logger.warning(
            "Check mismatch: %s expected %s, observed %.4g", item, exp_txt, observed
        )


def _check_rows(
    *,
    expected: DictConfig,
    n_rows: int,
    n_unassigned: float,
    dedup_audit: dict[float, DedupResult],
    controls: dict[str, ControlStats],
    expert_pairs: int,
) -> list[dict[str, str]]:
    """Compare the run with the expected numbers of the config."""
    rows: list[dict[str, str]] = []
    _check(rows, "proteins (mask rows)", float(expected.n_proteins), float(n_rows))
    _check(rows, "unassigned proteins", float(expected.n_unassigned), n_unassigned)
    for tau_key, keys in expected.dedup.items():
        result = dedup_audit.get(float(tau_key))
        if result is None:
            continue
        for key, value in keys.items():
            _check(
                rows,
                f"tau={tau_key} {key}",
                float(value),
                float(result.summary.get(key, float("nan"))),
            )
    for kind, value in expected.n_strata.items():
        stats = controls[str(kind)]
        _check(rows, f"{kind} strata", float(value), float(stats.n_strata or 0))
    tol_fk = float(expected.tolerance.frac_kept)
    for kind, value in expected.frac_kept.items():
        observed = float(controls[str(kind)].per_mask["frac_kept"].mean())
        _check(rows, f"{kind} frac_kept (mean)", float(value), observed, tol_fk)
    tol_dc = float(expected.tolerance.mean_abs_degree_change)
    for kind, value in expected.mean_abs_degree_change.items():
        observed = float(controls[str(kind)].per_mask["mean_abs_degree_change"].mean())
        _check(rows, f"{kind} mean |degree change|", float(value), observed, tol_dc)
    _check(
        rows,
        "expert pairs Jaccard > 0.2",
        float(expected.expert_jaccard_pairs),
        float(expert_pairs),
    )
    surviving = controls["curveball"].per_mask["pairs_surviving"].max()
    _check(
        rows,
        "curveball pairs surviving (max over masks)",
        float(expected.curveball_pairs_surviving),
        float(surviving),
    )
    return rows


def _fmt_table(df: pd.DataFrame) -> list[str]:
    """Render a small DataFrame as indented fixed-width text."""
    return ["  " + line for line in df.to_string(index=False).splitlines()]


def _write_audit(
    *,
    path: Path,
    cfg: DictConfig,
    git_sha: str,
    inputs: dict[str, Path],
    input_summary: dict[str, float],
    dedup_audit: dict[float, DedupResult],
    variants: dict[str, DedupResult],
    primary: DedupResult,
    primary_summary: dict[str, float],
    strata_table: pd.DataFrame,
    controls: dict[str, ControlStats],
    extra_controls: list[ControlStats],
    check_rows: list[dict[str, str]],
    stale_files: list[str],
    manifest: pd.DataFrame,
) -> None:
    """Render ``reports/logs/masks_audit.txt``."""
    lines: list[str] = [
        "Deduplicated expert mask and control masks (ADR-0020/0021)",
        "=" * 72,
        "",
        f"Run date (UTC)  : {datetime.now(tz=UTC).isoformat()}",
        f"Git SHA         : {git_sha}",
        f"Global seed     : {int(cfg.seed)}",
        "Patient data    : none (SomaScan matrix read for column names only)",
        "",
        "Inputs (sha256):",
    ]
    for name, p in inputs.items():
        lines.append(f"  {name:22s} {sha256_file(p)}  {p.name}")
    lines += [
        "  Row order check       : mask rows == aptamer_meta.SeqId == "
        "somascan_log2 columns (OK)",
        "",
        "1. Input pathway mask (`unassigned` column excluded)",
        "-" * 56,
        f"  pathways {int(input_summary['K'])}, connections "
        f"{int(input_summary['nnz'])}, covered proteins "
        f"{int(input_summary['covered_proteins'])}, median size "
        f"{input_summary['size_median']:.0f}, mean pathways per protein "
        f"{input_summary['mean_degree']:.2f}",
        "",
        "2. Dedup by overlap coefficient (ADR-0020)",
        "-" * 42,
    ]
    dedup_rows = []
    for label, res in [
        *[(f"tau={t:.1f} largest_first", r) for t, r in dedup_audit.items()],
        *[(f"{n} ({r.summary['order']})", r) for n, r in variants.items()],
    ]:
        s = res.summary
        dedup_rows.append(
            {
                "variant": label,
                "K": s["K"],
                "KEGG": s.get("K_KEGG", 0),
                "Reactome": s.get("K_Reactome", 0),
                "covered": s["covered_kept"],
                "nnz": s["nnz"],
                "median_size": s["median_size"],
                "mean_degree": round(s["mean_degree"], 2),
                "dropped": s["n_dropped"],
            }
        )
    lines += _fmt_table(pd.DataFrame(dedup_rows))
    lines.append("")
    for name, res in variants.items():
        lost = int(res.summary["covered_input"] - res.summary["covered_kept"])
        if lost:
            lines += [
                f"  {name} loses {lost} assigned proteins: their rows are zero "
                "and they are not",
                "  in unassigned_rows.npy either (the dense block is fixed to "
                "the expert_tau1 zero rows).",
            ]
    lines += [
        "  smallest_first drops a pathway only if its proteins stay covered, so "
        "coverage holds.",
        "",
        "3. Primary expert mask (expert_tau1)",
        "-" * 36,
    ]
    for key, value in primary_summary.items():
        lines.append(f"  {key:22s} {value:g}")
    top = primary.nodes.assign(n_aliases=primary.nodes["aliases"].map(len))
    top = top.sort_values("n_aliases", ascending=False, kind="stable").head(10)
    lines += ["", "  Nodes with most aliases:"]
    for _, row in top.iterrows():
        lines.append(
            f"    {row['pathway_id']:14s} {row['source_db']:9s} size "
            f"{row['size']:4d} aliases {row['n_aliases']:3d}  {row['name']}"
        )
    lines += [
        "",
        "4. Degree strata of the primary control (at least "
        f"{cfg.masks.permutations[0].min_stratum_size} proteins)",
        "-" * 62,
    ]
    lines += _fmt_table(strata_table)
    lines += [
        "",
        "5. Control masks vs expert_tau1 (mean (sd) [min, max] over masks)",
        "-" * 66,
    ]
    for stats in [*controls.values(), *extra_controls]:
        df = stats.per_mask
        strata_txt = "-" if stats.n_strata is None else str(stats.n_strata)
        lines += [
            f"  {stats.kind}: {stats.n_masks} masks, strata {strata_txt}",
            f"    frac kept             {_describe(df['frac_kept'])}",
            f"    mean |degree change|  {_describe(df['mean_abs_degree_change'])}",
            f"    M'ᵀM' == MᵀM          {int(df['gram_equal'].sum())}/{len(df)}"
            + (
                " (not expected: Curveball breaks overlaps)"
                if stats.n_strata is None
                else ""
            ),
        ]
    cb = controls["curveball"]
    if cb.curveball_logs:
        steps = [s for s, _ in cb.curveball_logs[0].trace]
        trace = np.array([[v for _, v in log.trace] for log in cb.curveball_logs])
        n_failed = sum(log.n_failed for log in cb.curveball_logs)
        n_empty = sum(log.n_empty_pool for log in cb.curveball_logs)
        n_total = sum(log.n_steps for log in cb.curveball_logs)
        lines += [
            "",
            "6. Curveball mixing diagnostic",
            "-" * 30,
            f"  steps per mask {cb.curveball_logs[0].n_steps}; failed steps "
            f"{n_failed}/{n_total} (empty pool {n_empty}); failed steps count "
            "as steps (Carstens 2015).",
            "  After the tau=1 dedup no node is nested in another, so a failed "
            "step needs a",
            "  subset relation created by earlier trades.",
            f"  max Jaccard of the expert pairs > 0.2: "
            f"{_describe(cb.per_mask['pairs_max_jaccard'])}",
            f"  expert pairs still > 0.2 (max over masks): "
            f"{int(cb.per_mask['pairs_surviving'].max())}",
            f"  any node pairs with Jaccard > 0.2 per mask: "
            f"{_describe(cb.per_mask['n_pairs_jaccard_gt'])}",
            "  fraction of expert connections kept (mean [min, max] over masks):",
        ]
        for i, step in enumerate(steps):
            col = trace[:, i]
            lines.append(
                f"    step {step:6d}  {col.mean():.4f} [{col.min():.4f}, "
                f"{col.max():.4f}]"
            )
    lines += [
        "",
        "7. Checks against the expected values",
        "-" * 35,
    ]
    lines += _fmt_table(pd.DataFrame(check_rows))
    lines += [
        "",
        "8. Outputs",
        "-" * 10,
        f"  directory {Path(str(cfg.masks.output_dir))}",
        f"  files in manifest {len(manifest)} "
        f"({int(manifest['kind'].isin(['nodes', 'unassigned_rows']).sum())} "
        "metadata files)",
    ]
    for kind, count in manifest["kind"].value_counts().sort_index().items():
        lines.append(f"    {kind:22s} {count}")
    expert_row = manifest.loc[manifest["file"] == "expert_tau1.npz"]
    if len(expert_row):
        lines.append(f"  expert_tau1.npz sha256 {expert_row['sha256'].iloc[0]}")
    if stale_files:
        lines += [
            f"  WARNING: {len(stale_files)} .npz files in the directory are not "
            "in this manifest:",
            *[f"    {name}" for name in stale_files[:20]],
        ]
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote audit to %s", path)


def _strata_table(expert: np.ndarray, min_size: int | None) -> pd.DataFrame:
    """Degree range, size and connection share of every stratum."""
    degrees = expert.sum(axis=1)
    total = degrees.sum()
    rows = []
    for i, idx in enumerate(degree_strata(degrees, min_size), start=1):
        d = degrees[idx]
        rows.append(
            {
                "stratum": i,
                "degree_min": int(d.min()),
                "degree_max": int(d.max()),
                "n_proteins": int(idx.size),
                "connections_pct": round(100.0 * d.sum() / total, 2),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------


@hydra.main(version_base=None, config_path="../configs", config_name="masks")
def main(cfg: DictConfig) -> None:
    """Build and save the expert and control masks, then write the audit."""
    set_all_seeds(int(cfg.seed))
    mcfg = cfg.masks
    logger.info("Building expert and control masks (seed=%d)", int(cfg.seed))

    inputs = {
        "pathway_mask": Path(str(cfg.data.outputs.pathway_mask_npz)),
        "pathway_meta": Path(str(cfg.data.outputs.pathway_meta_parquet)),
        "aptamer_meta": Path(str(cfg.data.outputs.aptamer_meta_parquet)),
    }
    log2_path = Path(str(cfg.data.outputs.somascan_log2_parquet))
    out_dir = ensure_dir(Path(str(mcfg.output_dir)))
    audit_path = Path(str(mcfg.audit_log))

    raw_mask = sparse.load_npz(inputs["pathway_mask"])
    meta = pd.read_parquet(inputs["pathway_meta"])
    aptamer_meta = pd.read_parquet(inputs["aptamer_meta"])
    n_rows = int(raw_mask.shape[0])
    _check_row_order(aptamer_meta, log2_path, n_rows)
    logger.info("Input mask %s, %d metadata rows", raw_mask.shape, len(meta))

    jac_thr = float(mcfg.audit.jaccard_threshold)
    is_pathway = np.asarray(meta.index.astype(str) != UNASSIGNED_NODE_ID)
    input_summary = mask_summary(raw_mask[:, np.flatnonzero(is_pathway)], jac_thr)

    # --- Expert masks (ADR-0020). -------------------------------------------
    manifest: list[dict[str, Any]] = []
    dedup_audit = {
        float(t): dedup_mask(raw_mask, meta, tau=float(t), order="largest_first")
        for t in mcfg.expert.audit_taus
    }
    expert_specs = [mcfg.expert.primary, *mcfg.expert.variants]
    expert_results: dict[str, DedupResult] = {}
    for spec in expert_specs:
        tau, order = float(spec.tau), _dedup_order(str(spec.order))
        cached = dedup_audit.get(tau) if order == "largest_first" else None
        result = cached or dedup_mask(raw_mask, meta, tau=tau, order=order)
        expert_results[str(spec.name)] = result

    primary = expert_results[str(mcfg.expert.primary.name)]
    expert = primary.mask
    unassigned_rows = np.flatnonzero(expert.sum(axis=1) == 0).astype(np.int64)
    if is_pathway.all():
        raise ValueError("pathway_meta has no `unassigned` row (ADR-0005).")
    unassigned_col = np.flatnonzero(~is_pathway)[0]
    stage24_unassigned = np.flatnonzero(
        np.asarray(raw_mask[:, unassigned_col].todense()).ravel() > 0
    )
    if not np.array_equal(unassigned_rows, stage24_unassigned):
        raise RuntimeError(
            "Zero rows of the deduplicated mask differ from the input mask's "
            "`unassigned` column: the dedup lost coverage."
        )

    for name, result in expert_results.items():
        kind = "expert" if name == str(mcfg.expert.primary.name) else "expert_expl"
        if result.mask.shape[0] != n_rows:
            raise RuntimeError(f"{name}: wrong number of rows.")
        path = out_dir / f"{name}.npz"
        sha = save_mask_npz(path, result.mask)
        manifest.append(_manifest_row(path, kind, None, result.mask, sha))
        nodes_path = out_dir / f"{name}_nodes.parquet"
        result.nodes.to_parquet(nodes_path, index=False)
        manifest.append(
            _manifest_row(nodes_path, "nodes", None, None, sha256_file(nodes_path))
        )
        logger.info("Saved %s (K=%d)", name, result.mask.shape[1])

    unassigned_path = out_dir / "unassigned_rows.npy"
    np.save(unassigned_path, unassigned_rows)
    manifest.append(
        _manifest_row(
            unassigned_path,
            "unassigned_rows",
            None,
            None,
            sha256_file(unassigned_path),
        )
    )

    primary_summary = mask_summary(expert, jac_thr)
    expert_pairs = jaccard_pairs(expert, jac_thr)

    # --- Controls (ADR-0021). -----------------------------------------------
    seed_start = int(mcfg.seed_start)
    controls: dict[str, ControlStats] = {}
    for spec in mcfg.permutations:
        min_size = None if spec.min_stratum_size is None else int(spec.min_stratum_size)
        seeds = list(range(seed_start, seed_start + int(spec.n_masks)))
        controls[str(spec.kind)] = _build_permutations(
            expert=expert,
            min_size=min_size,
            seeds=seeds,
            out_dir=out_dir,
            kind=str(spec.kind),
            prefix=str(spec.prefix),
            manifest=manifest,
        )
    cb_cfg = mcfg.curveball
    controls[str(cb_cfg.kind)] = _build_curveball(
        expert=expert,
        seeds=list(range(seed_start, seed_start + int(cb_cfg.n_masks))),
        n_steps=int(cb_cfg.n_steps),
        log_every=int(cb_cfg.log_every),
        expert_pairs=expert_pairs,
        jaccard_threshold=jac_thr,
        out_dir=out_dir,
        kind=str(cb_cfg.kind),
        prefix=str(cb_cfg.prefix),
        manifest=manifest,
    )
    extra_seeds = list(range(seed_start, seed_start + int(mcfg.audit.n_masks_extra)))
    extra_controls = [
        _build_permutations(
            expert=expert,
            min_size=int(ms),
            seeds=extra_seeds,
            out_dir=None,
            kind=f"strata>={int(ms)} (audit only)",
            prefix="",
            manifest=manifest,
        )
        for ms in mcfg.audit.extra_min_stratum_sizes
    ]

    # --- Manifest, checks and audit. ----------------------------------------
    manifest_df = pd.DataFrame(manifest)
    manifest_df["seed"] = manifest_df["seed"].astype("Int64")
    manifest_df["K"] = manifest_df["K"].astype("Int64")
    manifest_df["nnz"] = manifest_df["nnz"].astype("Int64")
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)
    written = set(manifest_df["file"])
    stale = sorted(p.name for p in out_dir.glob("*.npz") if p.name not in written)

    check_rows = _check_rows(
        expected=mcfg.expected,
        n_rows=n_rows,
        n_unassigned=float(unassigned_rows.size),
        dedup_audit=dedup_audit,
        controls=controls,
        expert_pairs=len(expert_pairs),
    )
    min_primary = mcfg.permutations[0].min_stratum_size
    _write_audit(
        path=audit_path,
        cfg=cfg,
        git_sha=_resolve_git_sha(),
        inputs=inputs,
        input_summary=input_summary,
        dedup_audit=dedup_audit,
        variants={k: v for k, v in expert_results.items() if v is not primary},
        primary=primary,
        primary_summary=primary_summary,
        strata_table=_strata_table(
            expert, None if min_primary is None else int(min_primary)
        ),
        controls=controls,
        extra_controls=extra_controls,
        check_rows=check_rows,
        stale_files=stale,
        manifest=manifest_df,
    )
    n_mismatch = sum(row["status"] == "MISMATCH" for row in check_rows)
    logger.info(
        "Masks done — %d files in manifest, %d checks, %d mismatches",
        len(manifest_df),
        len(check_rows),
        n_mismatch,
    )
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(mcfg, resolve=True))


if __name__ == "__main__":
    main()
