"""Tests for the pathway download.

The four integration tests (file existence, manifest fields, minimum sizes,
UniProt uniqueness) act on the real artifacts written by
``scripts/00_download_pathways.py``. Each one ``pytest.skip``s with a clear
message when the artifacts are absent, so a fresh checkout that has not yet
run the download script does not break the suite.

The unit tests below exercise the pure parsers in
``tfm.data.pathway_download`` directly with synthetic inputs and run on every
``pytest`` invocation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tfm.data.pathway_download import (
    coverage_against_manifest,
    parse_hgnc_complete_set,
    parse_kegg_pathway_genes,
    parse_kegg_pathway_list,
    parse_kegg_version,
    parse_reactome_pathways,
    parse_reactome_uniprot_links,
    read_gmt,
    write_gmt,
)
from tfm.utils.io import project_root

REQUIRED_MANIFEST_FIELDS = {
    "kegg_version",
    "kegg_source_url",
    "kegg_download_date",
    "reactome_version",
    "reactome_source_url",
    "reactome_download_date",
    "script_git_sha",
}


# ----------------------------------------------------------------------
# Integration fixtures: skip cleanly when the download has not been run.
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def pathways_dir() -> Path:
    """Return the canonical pathway dump directory."""
    return project_root() / "data" / "external" / "pathways"


@pytest.fixture(scope="module")
def manifest(pathways_dir: Path) -> dict:
    manifest_path = pathways_dir / "MANIFEST.json"
    if not manifest_path.exists():
        pytest.skip(
            "MANIFEST.json not found — run scripts/00_download_pathways.py first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def kegg_gmt(pathways_dir: Path, manifest: dict) -> Path:
    gmt = pathways_dir / manifest["kegg_gmt_filename"]
    if not gmt.exists():
        pytest.skip(f"KEGG GMT not found at {gmt}.")
    return gmt


@pytest.fixture(scope="module")
def reactome_gmt(pathways_dir: Path, manifest: dict) -> Path:
    gmt = pathways_dir / manifest["reactome_gmt_filename"]
    if not gmt.exists():
        pytest.skip(f"Reactome GMT not found at {gmt}.")
    return gmt


@pytest.fixture(scope="module")
def id_mapping_df(pathways_dir: Path) -> pd.DataFrame:
    parquet = pathways_dir / "id_mapping.parquet"
    if not parquet.exists():
        pytest.skip(
            "id_mapping.parquet not found — run scripts/00_download_pathways.py first."
        )
    return pd.read_parquet(parquet)


# ----------------------------------------------------------------------
# Required integration tests.
# ----------------------------------------------------------------------


def test_pathway_files_exist(pathways_dir: Path, manifest: dict) -> None:
    """All artifacts named in ``MANIFEST.json`` must be on disk."""
    required = [
        manifest["kegg_gmt_filename"],
        manifest["reactome_gmt_filename"],
        manifest["id_mapping_filename"],
        "MANIFEST.json",
    ]
    missing = [name for name in required if not (pathways_dir / name).exists()]
    assert not missing, f"Missing pathway artifacts: {missing}"


def test_manifest_has_required_fields(manifest: dict) -> None:
    """``MANIFEST.json`` must carry every required field."""
    missing = REQUIRED_MANIFEST_FIELDS - manifest.keys()
    assert not missing, f"Missing manifest fields: {sorted(missing)}"
    for field in REQUIRED_MANIFEST_FIELDS:
        value = manifest[field]
        assert isinstance(value, str) and value, f"Empty manifest field: {field}"


def test_pathways_have_minimum_size(kegg_gmt: Path, reactome_gmt: Path) -> None:
    """Catch truncated downloads via lower-bound counts on each source."""
    kegg = read_gmt(kegg_gmt)
    reactome = read_gmt(reactome_gmt)
    assert (
        len(kegg) >= 100
    ), f"KEGG human pathways below 100 ({len(kegg)}) — likely truncated download."
    assert (
        len(reactome) >= 1000
    ), f"Reactome human pathways below 1000 ({len(reactome)}); likely truncated."


def test_id_mapping_is_unique_per_uniprot(id_mapping_df: pd.DataFrame) -> None:
    """Every UniProt accession must appear at most once in the mapping table."""
    assert "uniprot" in id_mapping_df.columns, "id_mapping must expose 'uniprot' column"
    duplicates = id_mapping_df["uniprot"].duplicated().sum()
    assert duplicates == 0, (
        f"{duplicates} duplicated UniProt ids in id_mapping. "
        "Multi-mapping is handled by the pathway mask (ADR-0005), not here."
    )


# ----------------------------------------------------------------------
# Unit tests on the pure parsers — no network needed.
# ----------------------------------------------------------------------


def test_parse_kegg_version_extracts_release_string() -> None:
    sample = (
        "kegg             Kyoto Encyclopedia of Genes and Genomes\n"
        "kegg             Release 109.0+/05-15, May 26\n"
        "                 Kanehisa Laboratories\n"
    )
    assert parse_kegg_version(sample) == "109.0+/05-15, May 26"


def test_parse_kegg_version_raises_when_no_release_line() -> None:
    with pytest.raises(ValueError):
        parse_kegg_version("no release here")


def test_parse_kegg_pathway_list_strips_path_prefix() -> None:
    sample = "path:hsa00010\tGlycolysis / Gluconeogenesis - Homo sapiens\n"
    assert parse_kegg_pathway_list(sample) == [
        ("hsa00010", "Glycolysis / Gluconeogenesis - Homo sapiens")
    ]


def test_parse_kegg_pathway_genes_collects_entrez_ids() -> None:
    sample = (
        "path:hsa00010\thsa:5230\n"
        "path:hsa00010\thsa:5232\n"
        "path:hsa00020\thsa:1431\n"
    )
    out = parse_kegg_pathway_genes(sample)
    assert out == {"hsa00010": {5230, 5232}, "hsa00020": {1431}}


def test_parse_reactome_pathways_filters_non_human() -> None:
    sample = (
        "R-HSA-1\tHuman pathway\tHomo sapiens\n"
        "R-MMU-1\tMouse pathway\tMus musculus\n"
    )
    assert parse_reactome_pathways(sample) == {"R-HSA-1": "Human pathway"}


def test_parse_reactome_uniprot_links_filters_non_human() -> None:
    sample = (
        "P12345\tR-HSA-1\turl\tname\tEVIDENCE\tHomo sapiens\n"
        "Q67890\tR-HSA-1\turl\tname\tEVIDENCE\tHomo sapiens\n"
        "Z00000\tR-MMU-1\turl\tname\tEVIDENCE\tMus musculus\n"
    )
    assert parse_reactome_uniprot_links(sample) == {"R-HSA-1": {"P12345", "Q67890"}}


def test_parse_hgnc_complete_set_explodes_and_dedupes_uniprot() -> None:
    tsv = (
        "symbol\tentrez_id\tuniprot_ids\n"
        "GENE1\t100\tP00001|Q00001\n"
        "GENE2\t200\tP00002\n"
        "GENE3\t300\t\n"
        # Same UniProt in two HGNC rows — keep first occurrence.
        "GENE4\t400\tP00001\n"
    )
    out = parse_hgnc_complete_set(tsv)
    assert set(out.columns) == {"uniprot", "entrez_gene_symbol", "entrez_gene_id"}
    assert out["uniprot"].is_unique
    assert set(out["uniprot"]) == {"P00001", "Q00001", "P00002"}
    by_uniprot = out.set_index("uniprot")["entrez_gene_symbol"].to_dict()
    assert by_uniprot["P00001"] == "GENE1"  # first wins, GENE4 dropped
    assert by_uniprot["P00002"] == "GENE2"


def test_write_gmt_and_read_gmt_roundtrip(tmp_path: Path) -> None:
    pathways = {
        ("hsa00010", "Glycolysis"): {"HK1", "PFKL", "ALDOA"},
        ("hsa00020", "TCA cycle"): {"CS"},
    }
    gmt_path = tmp_path / "test.gmt"
    write_gmt(gmt_path, pathways)
    parsed = {(pid, name): symbols for pid, name, symbols in read_gmt(gmt_path)}
    assert parsed == pathways


def test_write_gmt_drop_empty_skips_empty_pathways(tmp_path: Path) -> None:
    """``drop_empty=True`` must omit pathways with zero gene-symbol members."""
    pathways = {
        ("hsa00010", "Glycolysis"): {"HK1", "PFKL"},
        ("hsa99999", "No mappable members"): set(),
    }
    gmt_path = tmp_path / "test_drop_empty.gmt"
    write_gmt(gmt_path, pathways, drop_empty=True)
    rows = read_gmt(gmt_path)
    assert len(rows) == 1
    pathway_id, name, symbols = rows[0]
    assert (pathway_id, name) == ("hsa00010", "Glycolysis")
    assert symbols == {"HK1", "PFKL"}


def test_coverage_against_manifest_counts_intersection() -> None:
    pathways = {
        ("p1", "n1"): {"GENE_A", "GENE_B"},
        ("p2", "n2"): {"GENE_C"},
    }
    manifest = {"GENE_A", "GENE_C", "GENE_X", "GENE_Y"}
    fraction, hits, total = coverage_against_manifest(pathways, manifest)
    assert hits == 2 and total == 4
    assert fraction == pytest.approx(0.5)


def test_coverage_against_manifest_handles_empty_manifest() -> None:
    assert coverage_against_manifest({}, []) == (0.0, 0, 0)
