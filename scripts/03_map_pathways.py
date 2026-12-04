"""Entry point: build the protein × pathway connectivity mask.

Reads the composition config ``configs/stage2_4.yaml`` (base + ADNI data
+ mask parameters), loads ``data/interim/aptamer_meta.parquet`` and
the KEGG / Reactome dumps of ``00_download_pathways.py``, delegates the
explosion logic to :func:`tfm.data.pathways.build_pathway_mask` (ADR-0005,
ADR-0008, ADR-0015), and writes:

* ``data/processed/pathway_mask.npz`` — scipy CSR sparse matrix of shape
  ``(7005, n_pathways_kept + 1)``. The last column is the
  ``unassigned`` node (ADR-0005).
* ``data/processed/pathway_meta.parquet`` — one row per kept pathway
  plus a synthetic row for ``unassigned``.
* ``reports/logs/pathway_coverage.txt`` — human-readable coverage
  report consumed by the ADR-0005 checks and the ADR-0015 deliberation.

Methodology notes (read alongside the ADRs):

* The mapping is fit once over the full manifest. This is **not** a
  leakage violation because the mask is a deterministic property of
  metadata (UniProt / EntrezGeneSymbol per aptamer, pathway membership
  per pathway). No subject-level signal enters this stage. See the
  module docstring of ``src/tfm/data/pathways.py`` for the longer
  argument.
* `data/raw/` is not touched; reads come from `data/interim/` and
  `data/external/` only.
* Pathway database versions are pinned at download (ADR-0008) and
  copied verbatim from ``MANIFEST.json`` into the coverage-report
  header for traceability.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from scipy import sparse

from tfm.data.pathways import (
    UNASSIGNED_NODE_ID,
    CoverageStats,
    build_pathway_mask,
    load_pathway_db,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

_EXPECTED_APTAMER_COUNT: int = 7005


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


def _load_id_mapping(parquet_path: Path) -> dict[str, str]:
    """Load the HGNC UniProt → gene-symbol mapping into a dict.

    The pathway-download contract guarantees one row per UniProt (see
    ``tests/test_pathway_download.py::test_id_mapping_is_unique_per_uniprot``)
    so a flat ``dict`` is the correct shape.
    """
    df = pd.read_parquet(parquet_path)
    for col in ("uniprot", "entrez_gene_symbol"):
        if col not in df.columns:
            raise ValueError(
                f"id_mapping parquet missing column {col!r}; got {df.columns.tolist()}"
            )
    df = df.dropna(subset=["uniprot", "entrez_gene_symbol"])
    df["uniprot"] = df["uniprot"].astype(str).str.strip()
    df["entrez_gene_symbol"] = df["entrez_gene_symbol"].astype(str).str.strip()
    df = df.loc[(df["uniprot"] != "") & (df["entrez_gene_symbol"] != "")]
    return dict(zip(df["uniprot"], df["entrez_gene_symbol"], strict=True))


def _format_summary_stats(stats: dict[str, float]) -> str:
    """Render a stats dict as a compact one-line string."""
    pairs = [f"{k}={v:.2f}" for k, v in stats.items()]
    return ", ".join(pairs)


def _write_coverage_report(
    *,
    path: Path,
    manifest: dict[str, object],
    git_sha: str,
    seed: int,
    coverage: CoverageStats,
) -> None:
    """Render the pathway-mask coverage report to ``path``."""
    ensure_dir(path.parent)

    n = coverage.n_aptamers_total
    n_with = coverage.n_aptamers_with_symbol
    n_pre = coverage.n_aptamers_in_any_pathway_pre_explosion
    n_post = coverage.n_aptamers_in_any_pathway_post_explosion
    n_un = coverage.n_aptamers_unassigned
    pct_with = 100.0 * n_with / n
    pct_pre = 100.0 * n_pre / n
    pct_post = 100.0 * n_post / n
    pct_un = 100.0 * n_un / n
    pct_ungene = 100.0 * (n - n_with) / n
    max_size_label = (
        "inf (no upper bound)" if coverage.max_size is None else coverage.max_size
    )

    lines: list[str] = [
        "Protein → gene → pathway mask coverage report",
        "==========================================================",
        "",
        f"KEGG release          : {manifest.get('kegg_version', 'unknown')}",
        f"Reactome release      : {manifest.get('reactome_version', 'unknown')}",
        f"HGNC last-modified    : {manifest.get('hgnc_download_date', 'unknown')}",
        f"Download git SHA      : {manifest.get('script_git_sha', 'unknown')}",
        f"Mask run date         : {datetime.now(tz=UTC).isoformat()}",
        f"Mask git SHA          : {git_sha}",
        f"Mask run seed         : {seed}",
        "",
        "Filters applied:",
        f"  min_size = {coverage.min_size}",
        f"  max_size = {max_size_label}",
        "",
        "1. Aptamer coverage (ADR-0005)",
        "------------------------------",
        f"  Total aptamers                          : {n}",
        f"  Aptamers with any resolved gene symbol  : {n_with} ({pct_with:.2f}%)",
        f"  Aptamers ungeneable (no symbol at all)  : {n - n_with} ({pct_ungene:.2f}%)",
        f"  Aptamers in >=1 pathway, pre-explosion  : {n_pre} ({pct_pre:.2f}%)",
        f"  Aptamers in >=1 pathway, post-explosion : {n_post} ({pct_post:.2f}%)",
        f"  Aptamers routed to `unassigned`         : {n_un} ({pct_un:.2f}%)",
        "",
        "2. Distribution of pathways per aptamer (kept block, "
        "aptamers with >=1 pathway)",
        "-----------------------------------------------------"
        "----------------------------",
        f"  {_format_summary_stats(coverage.pathways_per_aptamer)}",
        "",
        "3. Distribution of aptamers per pathway",
        "---------------------------------------",
        "  Pre-filter (all input pathways):",
        f"    {_format_summary_stats(coverage.aptamers_per_pathway_prefilter)}",
        "  Post-filter (kept pathways only):",
        f"    {_format_summary_stats(coverage.aptamers_per_pathway_postfilter)}",
        "",
        "4. Pathway filter counts",
        "------------------------",
        f"  Input pathways          : {coverage.n_pathways_input}",
        f"  Dropped (< min_size={coverage.min_size}) : "
        f"{coverage.n_pathways_below_min_size}",
        f"  Dropped (> max_size={coverage.max_size}) : "
        f"{coverage.n_pathways_above_max_size}",
        f"  Kept                    : {coverage.n_pathways_kept}",
        "",
        "5. Top-10 largest pathways pre-filter (id | name | source | "
        "aptamers-mapped)",
        "-------------------------------------------------------------"
        "--------------",
    ]
    for pid, name, source, size in coverage.largest_pathways_prefilter:
        lines.append(f"  {pid:14s} | {source:9s} | {size:5d} | {name}")
    lines += [
        "",
        "6. Sample of `unassigned` aptamer Target names (up to 25)",
        "---------------------------------------------------------",
    ]
    if coverage.unassigned_targets_sample:
        for t in coverage.unassigned_targets_sample:
            lines.append(f"  - {t}")
    else:
        lines.append("  (no aptamers routed to unassigned in this run)")
    lines += [
        "",
        "Notes:",
        f"  - `unassigned` (id={UNASSIGNED_NODE_ID!r}) routes both ungeneable "
        "aptamers (ADR-0005) and aptamers whose symbols are absent from every "
        "kept pathway. Both routes are caught by `test_no_orphan_aptamer`.",
        "  - Pre-explosion column above uses only the manifest's "
        "`EntrezGeneSymbol`; post-explosion adds HGNC-mapped symbols from "
        "every UniProt token (ADR-0005 union).",
        "  - Pathway sizes here are `size_in_mask` (aptamers actually mapped "
        "to the pathway), not the full GMT-member count; both numbers live in "
        "`pathway_meta.parquet`.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote coverage report to %s", path)


@hydra.main(version_base=None, config_path="../configs", config_name="stage2_4")
def main(cfg: DictConfig) -> None:
    """Build the pathway mask, persist artifacts, and write the report."""
    set_all_seeds(int(cfg.seed))
    logger.info("Protein → gene → pathway mapping (seed=%d)", int(cfg.seed))

    data_cfg = cfg.data
    aptamer_meta_path = Path(str(data_cfg.outputs.aptamer_meta_parquet))
    mask_path = Path(str(data_cfg.outputs.pathway_mask_npz))
    meta_path = Path(str(data_cfg.outputs.pathway_meta_parquet))
    coverage_log_path = Path(str(data_cfg.outputs.pathway_coverage_log))

    kegg_path = Path(str(cfg.pathway_sources.kegg_gmt))
    reactome_path = Path(str(cfg.pathway_sources.reactome_gmt))
    id_mapping_path = Path(str(cfg.pathway_sources.id_mapping_parquet))
    manifest_path = Path(str(cfg.pathway_sources.manifest_json))

    logger.info("Reading inputs:")
    logger.info("  aptamer_meta : %s", aptamer_meta_path)
    logger.info("  KEGG GMT     : %s", kegg_path)
    logger.info("  Reactome GMT : %s", reactome_path)
    logger.info("  HGNC mapping : %s", id_mapping_path)
    logger.info("  MANIFEST.json: %s", manifest_path)

    aptamer_meta = pd.read_parquet(aptamer_meta_path)
    if len(aptamer_meta) != _EXPECTED_APTAMER_COUNT:
        raise ValueError(
            f"Mask pre-flight: aptamer_meta has {len(aptamer_meta)} rows, "
            f"expected {_EXPECTED_APTAMER_COUNT} (ADR-0005). Upstream drift — "
            "investigate."
        )

    pathway_db = load_pathway_db([kegg_path, reactome_path])
    id_mapping = _load_id_mapping(id_mapping_path)
    manifest: dict[str, object] = json.loads(manifest_path.read_text(encoding="utf-8"))

    max_size_cfg = cfg.pathway_mask.max_size
    max_size: int | None
    if max_size_cfg is None:
        max_size = None
        logger.warning(
            "Running with max_size=None (no upper-bound). This mode is for "
            "ADR-0015 evidence gathering — do NOT consume the resulting "
            "artifacts as a production mask."
        )
    else:
        max_size = int(max_size_cfg)

    mask, pathway_meta, coverage = build_pathway_mask(
        aptamer_meta,
        pathway_db,
        id_mapping=id_mapping,
        min_size=int(cfg.pathway_mask.min_size),
        max_size=max_size,
    )

    # Persist artifacts.
    ensure_dir(mask_path.parent)
    sparse.save_npz(str(mask_path), mask)
    logger.info(
        "Wrote pathway mask (shape=%s, nnz=%d) to %s",
        mask.shape,
        mask.nnz,
        mask_path,
    )
    ensure_dir(meta_path.parent)
    pathway_meta.to_parquet(meta_path)
    logger.info("Wrote pathway meta (rows=%d) to %s", len(pathway_meta), meta_path)

    # Pin a JSON-friendly mirror of the coverage stats on the meta DataFrame's
    # parquet sidecar would require a separate file; instead, log the snapshot
    # so the audit train (logs + report + parquet) is self-consistent.
    logger.info(
        "Coverage stats: %s", json.dumps(_jsonable_coverage(coverage), indent=2)
    )

    _write_coverage_report(
        path=coverage_log_path,
        manifest=manifest,
        git_sha=_resolve_git_sha(),
        seed=int(cfg.seed),
        coverage=coverage,
    )

    print(
        "Pathway mask done — "
        f"n_pathways_kept={coverage.n_pathways_kept}, "
        f"n_unassigned={coverage.n_aptamers_unassigned}, "
        f"coverage_pre/post={coverage.n_aptamers_in_any_pathway_pre_explosion}/"
        f"{coverage.n_aptamers_in_any_pathway_post_explosion}/"
        f"{coverage.n_aptamers_total} "
        f"(max_size={'inf' if coverage.max_size is None else coverage.max_size})"
    )


def _jsonable_coverage(coverage: CoverageStats) -> dict[str, object]:
    """Convert a :class:`CoverageStats` to a JSON-serializable dict."""
    raw = asdict(coverage)
    raw["largest_pathways_prefilter"] = [
        list(t) for t in raw["largest_pathways_prefilter"]
    ]
    return raw


if __name__ == "__main__":
    # Hydra's @hydra.main captures CWD; keep absolute paths via config defaults.
    _ = os.getcwd
    main()
