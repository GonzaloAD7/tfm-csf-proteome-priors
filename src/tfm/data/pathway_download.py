"""Pure helpers for the pathway download.

This module contains parsing, GMT I/O and coverage-report logic that is shared
between ``scripts/00_download_pathways.py`` (the network-touching entry point)
and downstream tasks that need to read the pinned dumps. It deliberately does
**not** orchestrate downloads — that lives in the script. Keeping these helpers
side-effect free makes them unit-testable without a network round-trip.

See ADR-0008 for source choice and version-pinning policy.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import sleep

import pandas as pd

USER_AGENT = "tfm-pathway-proteomics/0.1 (academic; KEGG/Reactome download)"
KEGG_INFO_URL = "https://rest.kegg.jp/info/kegg"
KEGG_PATHWAY_LIST_URL = "https://rest.kegg.jp/list/pathway/hsa"
KEGG_PATHWAY_LINK_URL = "https://rest.kegg.jp/link/hsa/pathway"
REACTOME_VERSION_URL = "https://reactome.org/ContentService/data/database/version"
REACTOME_PATHWAYS_URL = "https://reactome.org/download/current/ReactomePathways.txt"
REACTOME_UNIPROT_URL = (
    "https://reactome.org/download/current/UniProt2Reactome_All_Levels.txt"
)
HGNC_COMPLETE_SET_URL = (
    "https://storage.googleapis.com/public-download-files/hgnc/"
    "tsv/tsv/hgnc_complete_set.txt"
)
HUMAN_TAXON = "Homo sapiens"


@dataclass(frozen=True)
class FetchedResource:
    """An HTTP response body plus the headers we care about."""

    body: str
    last_modified: str | None


def fetch_text(
    url: str,
    *,
    retries: int = 3,
    backoff_seconds: float = 2.0,
    timeout: float = 60.0,
) -> FetchedResource:
    """GET ``url`` and return its body as text plus the ``Last-Modified`` header.

    Args:
        url: Absolute URL to fetch.
        retries: Number of retries on transient ``URLError``/5xx responses.
        backoff_seconds: Multiplicative backoff between retries.
        timeout: Per-request timeout in seconds.

    Returns:
        A ``FetchedResource`` with the decoded body (UTF-8) and, when present,
        the value of the response's ``Last-Modified`` header.

    Raises:
        urllib.error.URLError: If all retries fail.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                last_modified = response.headers.get("Last-Modified")
                return FetchedResource(
                    body=raw.decode("utf-8", errors="replace"),
                    last_modified=last_modified,
                )
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == retries:
                break
            sleep(backoff_seconds * (attempt + 1))

    raise urllib.error.URLError(
        f"Failed to fetch {url} after {retries + 1} attempts: {last_error}"
    )


def parse_kegg_version(info_text: str) -> str:
    """Extract the KEGG release identifier from the ``/info/kegg`` body.

    KEGG returns lines like ``kegg             Release 109.0+/05-15, May 26``.
    We capture the trailing release string (everything after ``Release``).

    Args:
        info_text: Raw response from ``https://rest.kegg.jp/info/kegg``.

    Returns:
        The release string, e.g. ``"109.0+/05-15, May 26"``.

    Raises:
        ValueError: If no release line can be found.
    """
    match = re.search(r"Release\s+(?P<version>.+)", info_text)
    if match is None:
        raise ValueError("Could not find a 'Release' line in the KEGG info body")
    return match.group("version").strip()


def parse_kegg_pathway_list(text: str) -> list[tuple[str, str]]:
    """Parse the human pathway list returned by ``/list/pathway/hsa``.

    Args:
        text: Raw response body. Each line is ``hsa00010<TAB>Glycolysis ...``.

    Returns:
        List of ``(pathway_id, pathway_name)``; pathway ids are normalised to
        the ``hsa#####`` form (the prefix ``path:`` if present is stripped).
    """
    pathways: list[tuple[str, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        raw_id = parts[0].strip()
        pathway_id = raw_id.split(":", 1)[1] if ":" in raw_id else raw_id
        name = parts[1].strip()
        pathways.append((pathway_id, name))
    return pathways


def parse_kegg_pathway_genes(text: str) -> dict[str, set[int]]:
    """Parse pathway↔Entrez links from ``/link/hsa/pathway``.

    KEGG returns lines of the form
    ``path:hsa00010<TAB>hsa:5230``. We strip both prefixes and collect the
    Entrez IDs as integers.

    Args:
        text: Raw response body.

    Returns:
        A mapping ``pathway_id -> {entrez_id, ...}``. Pathway ids are
        normalised to ``hsa#####``.
    """
    by_pathway: dict[str, set[int]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        raw_path, raw_gene = parts[0].strip(), parts[1].strip()
        pathway_id = raw_path.split(":", 1)[1] if ":" in raw_path else raw_path
        gene_token = raw_gene.split(":", 1)[1] if ":" in raw_gene else raw_gene
        try:
            entrez_id = int(gene_token)
        except ValueError:
            continue
        by_pathway.setdefault(pathway_id, set()).add(entrez_id)
    return by_pathway


def parse_reactome_pathways(text: str) -> dict[str, str]:
    """Parse ``ReactomePathways.txt`` keeping only ``Homo sapiens`` rows.

    Format: ``stable_id<TAB>name<TAB>species``.

    Args:
        text: Raw file body.

    Returns:
        ``pathway_id -> name`` for human pathways only.
    """
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        pathway_id, name, species = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if species == HUMAN_TAXON:
            out[pathway_id] = name
    return out


def parse_reactome_uniprot_links(text: str) -> dict[str, set[str]]:
    """Parse ``UniProt2Reactome_All_Levels.txt`` keeping ``Homo sapiens`` rows.

    Format: ``uniprot<TAB>pathway_id<TAB>url<TAB>name<TAB>evidence<TAB>species``.

    Args:
        text: Raw file body.

    Returns:
        ``pathway_id -> {uniprot_accession, ...}`` restricted to human.
    """
    by_pathway: dict[str, set[str]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        stripped = [p.strip() for p in parts[:6]]
        uniprot, pathway_id, _url, _name, _evidence, species = stripped
        if species != HUMAN_TAXON or not uniprot or not pathway_id:
            continue
        by_pathway.setdefault(pathway_id, set()).add(uniprot)
    return by_pathway


def parse_hgnc_complete_set(text: str) -> pd.DataFrame:
    """Build the long-form UniProt ↔ symbol ↔ Entrez table from the HGNC TSV.

    HGNC's ``uniprot_ids`` column is pipe-delimited (one gene can list
    multiple UniProts). We explode it so each row holds one UniProt.
    Rows without UniProt or without symbol are dropped. Duplicate UniProts
    (rare paralog overlap) are deduplicated keeping the first occurrence,
    which is enough to satisfy ``test_id_mapping_is_unique_per_uniprot``;
    multi-UniProt explosion at the *aptamer* level is handled in the pathway
    mapping (:mod:`tfm.data.pathways`) per ADR-0005.

    Args:
        text: Raw HGNC ``hgnc_complete_set.txt`` body.

    Returns:
        DataFrame with columns ``uniprot``, ``entrez_gene_symbol``,
        ``entrez_gene_id`` (the last as nullable Int64).
    """
    from io import StringIO

    df = pd.read_csv(
        StringIO(text),
        sep="\t",
        usecols=["symbol", "entrez_id", "uniprot_ids"],
        dtype={"symbol": "string", "uniprot_ids": "string"},
    )
    df = df.dropna(subset=["symbol", "uniprot_ids"])
    df["uniprot"] = df["uniprot_ids"].str.split("|")
    df = df.explode("uniprot")
    df["uniprot"] = df["uniprot"].str.strip()
    df = df[df["uniprot"].astype(bool)]

    df = df.rename(
        columns={"symbol": "entrez_gene_symbol", "entrez_id": "entrez_gene_id"}
    )
    df["entrez_gene_id"] = pd.to_numeric(df["entrez_gene_id"], errors="coerce").astype(
        "Int64"
    )
    df = df[["uniprot", "entrez_gene_symbol", "entrez_gene_id"]].reset_index(drop=True)
    df = df.drop_duplicates(subset=["uniprot"], keep="first").reset_index(drop=True)
    return df


def entrez_to_symbol(id_mapping: pd.DataFrame) -> dict[int, str]:
    """Build an Entrez-id → symbol lookup from the id_mapping table."""
    valid = id_mapping.dropna(subset=["entrez_gene_id"])
    return {
        int(row.entrez_gene_id): str(row.entrez_gene_symbol)
        for row in valid.itertuples(index=False)
    }


def uniprot_to_symbol(id_mapping: pd.DataFrame) -> dict[str, str]:
    """Build a UniProt → symbol lookup from the id_mapping table."""
    return {
        str(row.uniprot): str(row.entrez_gene_symbol)
        for row in id_mapping.itertuples(index=False)
    }


def kegg_pathways_to_symbols(
    pathway_list: Iterable[tuple[str, str]],
    pathway_to_entrez: Mapping[str, set[int]],
    entrez_lookup: Mapping[int, str],
) -> dict[tuple[str, str], set[str]]:
    """Convert KEGG pathway↔Entrez membership into pathway↔symbol membership.

    Pathways without any mappable symbol still appear with an empty set; the
    caller decides whether to drop them (pathway mapping) or keep them.
    """
    out: dict[tuple[str, str], set[str]] = {}
    for pathway_id, name in pathway_list:
        entrez_ids = pathway_to_entrez.get(pathway_id, set())
        symbols = {entrez_lookup[eid] for eid in entrez_ids if eid in entrez_lookup}
        out[(pathway_id, name)] = symbols
    return out


def reactome_pathways_to_symbols(
    pathway_names: Mapping[str, str],
    pathway_to_uniprot: Mapping[str, set[str]],
    uniprot_lookup: Mapping[str, str],
) -> dict[tuple[str, str], set[str]]:
    """Convert Reactome pathway↔UniProt membership into pathway↔symbol membership."""
    out: dict[tuple[str, str], set[str]] = {}
    for pathway_id, name in pathway_names.items():
        uniprots = pathway_to_uniprot.get(pathway_id, set())
        symbols = {uniprot_lookup[u] for u in uniprots if u in uniprot_lookup}
        out[(pathway_id, name)] = symbols
    return out


def write_gmt(
    path: str | Path,
    pathways: Mapping[tuple[str, str], set[str]],
    *,
    drop_empty: bool = False,
) -> Path:
    """Write a pathway → gene-symbol mapping in standard GMT format.

    GMT layout: ``pathway_id<TAB>name<TAB>symbol1<TAB>symbol2<TAB>...``.

    Args:
        path: Destination file.
        pathways: Mapping ``(id, name) -> {symbol, ...}``.
        drop_empty: If true, pathways with zero symbols are skipped.

    Returns:
        The normalised output path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for (pathway_id, name), symbols in pathways.items():
        if drop_empty and not symbols:
            continue
        members = sorted(symbols)
        lines.append("\t".join([pathway_id, name, *members]))
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def read_gmt(path: str | Path) -> list[tuple[str, str, set[str]]]:
    """Read a GMT file written by :func:`write_gmt`.

    Returns:
        List of ``(pathway_id, name, symbol_set)``.
    """
    rows: list[tuple[str, str, set[str]]] = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        pathway_id = parts[0]
        name = parts[1] if len(parts) > 1 else ""
        symbols = set(parts[2:]) if len(parts) > 2 else set()
        rows.append((pathway_id, name, symbols))
    return rows


def coverage_against_manifest(
    pathway_to_symbols: Mapping[tuple[str, str], set[str]],
    manifest_symbols: Iterable[str],
) -> tuple[float, int, int]:
    """Compute per-source manifest coverage by gene symbol.

    Args:
        pathway_to_symbols: ``(id, name) -> {symbol, ...}`` for one source.
        manifest_symbols: Iterable of unique gene symbols from the Cruchaga
            manifest (the join key per ADR-0005).

    Returns:
        ``(coverage_fraction, n_covered, n_total)``.
    """
    manifest_set = {s for s in manifest_symbols if isinstance(s, str) and s}
    if not manifest_set:
        return 0.0, 0, 0
    universe: set[str] = set()
    for symbols in pathway_to_symbols.values():
        universe.update(symbols)
    covered = manifest_set & universe
    return len(covered) / len(manifest_set), len(covered), len(manifest_set)


def render_coverage_report(
    *,
    kegg_version: str,
    reactome_version: str,
    hgnc_download_date: str | None,
    kegg_pathways: Mapping[tuple[str, str], set[str]],
    reactome_pathways: Mapping[tuple[str, str], set[str]],
    id_mapping_rows: int,
    manifest_symbols: Iterable[str] | None,
) -> str:
    """Compose the human-readable coverage report for ``reports/logs/``."""

    def _summarize(pathways: Mapping[tuple[str, str], set[str]]) -> tuple[int, int]:
        unique_symbols: set[str] = set()
        for symbols in pathways.values():
            unique_symbols.update(symbols)
        return len(pathways), len(unique_symbols)

    kegg_n_paths, kegg_n_symbols = _summarize(kegg_pathways)
    reactome_n_paths, reactome_n_symbols = _summarize(reactome_pathways)

    lines: list[str] = []
    lines.append("Pathway download coverage report")
    lines.append("=" * 40)
    lines.append(f"KEGG release: {kegg_version}")
    lines.append(f"Reactome release: {reactome_version}")
    lines.append(f"HGNC last-modified: {hgnc_download_date or 'n/a'}")
    lines.append(f"id_mapping rows (UniProt unique): {id_mapping_rows}")
    lines.append("")
    lines.append(f"KEGG human pathways: {kegg_n_paths}")
    lines.append(f"KEGG unique gene symbols across all pathways: {kegg_n_symbols}")
    lines.append(f"Reactome human pathways: {reactome_n_paths}")
    lines.append(
        f"Reactome unique gene symbols across all pathways: {reactome_n_symbols}"
    )

    if manifest_symbols is not None:
        manifest_set = {s for s in manifest_symbols if isinstance(s, str) and s}
        kegg_cov, kegg_hits, total = coverage_against_manifest(
            kegg_pathways, manifest_set
        )
        reactome_cov, reactome_hits, _ = coverage_against_manifest(
            reactome_pathways, manifest_set
        )
        union: set[str] = set()
        for symbols in kegg_pathways.values():
            union.update(symbols)
        for symbols in reactome_pathways.values():
            union.update(symbols)
        union_hits = len(manifest_set & union)
        union_cov = union_hits / total if total else 0.0
        lines.append("")
        lines.append(f"Cruchaga manifest gene symbols (unique, non-empty): {total}")
        lines.append(f"  in KEGG    : {kegg_hits} ({kegg_cov:.1%})")
        lines.append(f"  in Reactome: {reactome_hits} ({reactome_cov:.1%})")
        lines.append(f"  in union   : {union_hits} ({union_cov:.1%})")
    else:
        lines.append("")
        lines.append(
            "Cruchaga manifest not provided; coverage check skipped. "
            "Run again with the manifest path to fill this section."
        )
    return "\n".join(lines) + "\n"
