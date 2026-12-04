"""Download KEGG/Reactome dumps and pin their versions.

Run from the repository root::

    python scripts/00_download_pathways.py

This is the **only** place in the pipeline that talks to KEGG/Reactome
servers. Downstream tasks (`02_preprocess`, `03_map_pathways`, etc.) read
exclusively from ``data/external/pathways/``.

Outputs (under ``${paths.external}/pathways/``):

* ``kegg_<version>.gmt``          — human KEGG pathways, gene symbols.
* ``reactome_<version>.gmt``      — human Reactome pathways, gene symbols.
* ``id_mapping.parquet``          — UniProt ↔ EntrezGeneSymbol ↔ EntrezGeneID.
* ``MANIFEST.json``               — versions, source URLs, download timestamps,
                                    script git SHA.

Plus a coverage report at ``reports/logs/pathway_download.txt`` summarising
pathway counts and Cruchaga-manifest coverage (when the manifest is reachable).

Source choice and license rationale: see ADR-0008.

Plan B if KEGG REST is unreachable: re-fetch from a public KEGG mirror or a
colleague's previously-downloaded GMT and validate the ``kegg_version`` matches
the value recorded in ``MANIFEST.json``. Do not commit the resulting dump —
``data/external/pathways/`` is in ``.gitignore`` because of KEGG redistribution
restrictions.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig

from tfm.data.pathway_download import (
    HGNC_COMPLETE_SET_URL,
    KEGG_INFO_URL,
    KEGG_PATHWAY_LINK_URL,
    KEGG_PATHWAY_LIST_URL,
    REACTOME_PATHWAYS_URL,
    REACTOME_UNIPROT_URL,
    REACTOME_VERSION_URL,
    entrez_to_symbol,
    fetch_text,
    kegg_pathways_to_symbols,
    parse_hgnc_complete_set,
    parse_kegg_pathway_genes,
    parse_kegg_pathway_list,
    parse_kegg_version,
    parse_reactome_pathways,
    parse_reactome_uniprot_links,
    reactome_pathways_to_symbols,
    render_coverage_report,
    uniprot_to_symbol,
    write_gmt,
)
from tfm.utils.io import ensure_dir, project_root
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

CRUCHAGA_MANIFEST_NAME = (
    "ADNI_Cruchaga_lab_CSF_SOMAscan7k_analyte_information_20_06_2023.csv"
)


def _git_sha() -> str:
    """Return the current commit SHA, or ``"unknown"`` if git is unavailable."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root()),
            stderr=subprocess.DEVNULL,
        )
        return sha.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (seconds resolution)."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _safe_version_token(version: str) -> str:
    """Make a version string safe for use as a filename component."""
    keep = []
    for ch in version:
        if ch.isalnum() or ch in {".", "-", "_"}:
            keep.append(ch)
        elif ch == "+":
            keep.append("p")
        else:
            keep.append("_")
    token = "".join(keep).strip("_")
    return token or "unknown"


def _load_manifest_symbols(adni_dir: Path) -> set[str] | None:
    """Read unique non-empty gene symbols from the Cruchaga manifest, if present."""
    manifest_path = adni_dir / CRUCHAGA_MANIFEST_NAME
    if not manifest_path.exists():
        logger.warning(
            "Cruchaga analyte manifest not found at %s; coverage check skipped.",
            manifest_path,
        )
        return None
    df = pd.read_csv(manifest_path, usecols=["EntrezGeneSymbol"])
    symbols = {
        str(s).strip()
        for s in df["EntrezGeneSymbol"].dropna().tolist()
        if str(s).strip()
    }
    logger.info("Loaded %d unique gene symbols from Cruchaga manifest.", len(symbols))
    return symbols


@hydra.main(version_base=None, config_path="../configs", config_name="base")
def main(cfg: DictConfig) -> None:
    """Download KEGG, Reactome and HGNC dumps; emit MANIFEST.json + coverage report."""
    set_all_seeds(int(cfg.seed))

    pathways_dir = ensure_dir(Path(cfg.paths.external) / "pathways")
    logs_dir = ensure_dir(Path(cfg.paths.logs))
    adni_dir = Path(str(cfg.paths.adni_data_dir))

    logger.info("Pathway download starting; outputs -> %s", pathways_dir)

    # KEGG ---------------------------------------------------------------
    logger.info("Fetching KEGG version info: %s", KEGG_INFO_URL)
    kegg_info = fetch_text(KEGG_INFO_URL)
    kegg_version = parse_kegg_version(kegg_info.body)
    kegg_download_date = _now_iso()
    logger.info("KEGG release: %s", kegg_version)

    logger.info("Fetching KEGG pathway list: %s", KEGG_PATHWAY_LIST_URL)
    kegg_list_text = fetch_text(KEGG_PATHWAY_LIST_URL).body
    kegg_pathway_list = parse_kegg_pathway_list(kegg_list_text)
    logger.info("KEGG returned %d human pathways.", len(kegg_pathway_list))

    logger.info("Fetching KEGG pathway↔gene links: %s", KEGG_PATHWAY_LINK_URL)
    kegg_links_text = fetch_text(KEGG_PATHWAY_LINK_URL).body
    kegg_pathway_to_entrez = parse_kegg_pathway_genes(kegg_links_text)

    # Reactome -----------------------------------------------------------
    logger.info("Fetching Reactome version: %s", REACTOME_VERSION_URL)
    reactome_version = fetch_text(REACTOME_VERSION_URL).body.strip()
    reactome_download_date = _now_iso()
    logger.info("Reactome release: %s", reactome_version)

    logger.info("Fetching Reactome pathway names: %s", REACTOME_PATHWAYS_URL)
    reactome_pathways_text = fetch_text(REACTOME_PATHWAYS_URL).body
    reactome_pathway_names = parse_reactome_pathways(reactome_pathways_text)
    logger.info("Reactome returned %d human pathways.", len(reactome_pathway_names))

    logger.info("Fetching Reactome UniProt links: %s", REACTOME_UNIPROT_URL)
    reactome_uniprot_text = fetch_text(REACTOME_UNIPROT_URL).body
    reactome_pathway_to_uniprot = parse_reactome_uniprot_links(reactome_uniprot_text)

    # HGNC mapping -------------------------------------------------------
    logger.info("Fetching HGNC complete set: %s", HGNC_COMPLETE_SET_URL)
    hgnc_resource = fetch_text(HGNC_COMPLETE_SET_URL)
    hgnc_download_date = hgnc_resource.last_modified or _now_iso()
    id_mapping = parse_hgnc_complete_set(hgnc_resource.body)
    logger.info("HGNC -> %d unique UniProt rows in id_mapping.", len(id_mapping))

    id_mapping_path = pathways_dir / "id_mapping.parquet"
    id_mapping.to_parquet(id_mapping_path, index=False)
    logger.info("Wrote id_mapping to %s", id_mapping_path)

    # Translate to gene-symbol GMTs --------------------------------------
    entrez_lookup = entrez_to_symbol(id_mapping)
    uniprot_lookup = uniprot_to_symbol(id_mapping)

    kegg_symbol_pathways = kegg_pathways_to_symbols(
        kegg_pathway_list, kegg_pathway_to_entrez, entrez_lookup
    )
    reactome_symbol_pathways = reactome_pathways_to_symbols(
        reactome_pathway_names, reactome_pathway_to_uniprot, uniprot_lookup
    )

    kegg_gmt_path = pathways_dir / f"kegg_{_safe_version_token(kegg_version)}.gmt"
    reactome_gmt_path = (
        pathways_dir / f"reactome_{_safe_version_token(reactome_version)}.gmt"
    )
    write_gmt(kegg_gmt_path, kegg_symbol_pathways, drop_empty=True)
    write_gmt(reactome_gmt_path, reactome_symbol_pathways, drop_empty=True)
    logger.info("Wrote %s and %s", kegg_gmt_path.name, reactome_gmt_path.name)

    # MANIFEST.json ------------------------------------------------------
    manifest: dict[str, Any] = {
        "kegg_version": kegg_version,
        "kegg_source_url": KEGG_INFO_URL,
        "kegg_download_date": kegg_download_date,
        "kegg_gmt_filename": kegg_gmt_path.name,
        "reactome_version": reactome_version,
        "reactome_source_url": REACTOME_VERSION_URL,
        "reactome_download_date": reactome_download_date,
        "reactome_gmt_filename": reactome_gmt_path.name,
        "hgnc_source_url": HGNC_COMPLETE_SET_URL,
        "hgnc_download_date": hgnc_download_date,
        "id_mapping_filename": id_mapping_path.name,
        "script_git_sha": _git_sha(),
    }
    manifest_path = pathways_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote MANIFEST: %s", manifest_path)

    # Coverage report ----------------------------------------------------
    manifest_symbols = _load_manifest_symbols(adni_dir)
    report_text = render_coverage_report(
        kegg_version=kegg_version,
        reactome_version=reactome_version,
        hgnc_download_date=hgnc_download_date,
        kegg_pathways=kegg_symbol_pathways,
        reactome_pathways=reactome_symbol_pathways,
        id_mapping_rows=len(id_mapping),
        manifest_symbols=manifest_symbols,
    )
    report_path = logs_dir / "pathway_download.txt"
    report_path.write_text(report_text, encoding="utf-8")
    logger.info("Wrote coverage report: %s", report_path)

    if manifest_symbols is not None:
        union_symbols: set[str] = set()
        for symbols in kegg_symbol_pathways.values():
            union_symbols.update(symbols)
        for symbols in reactome_symbol_pathways.values():
            union_symbols.update(symbols)
        coverage = len(manifest_symbols & union_symbols) / max(len(manifest_symbols), 1)
        if coverage < 0.70:
            logger.warning(
                "Cruchaga manifest coverage %.1f%% is below the 70%% target; "
                "investigate ID mapping before using the dumps.",
                100 * coverage,
            )
        else:
            logger.info("Cruchaga manifest coverage: %.1f%%", 100 * coverage)


if __name__ == "__main__":
    main()
