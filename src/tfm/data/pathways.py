"""Protein → gene → pathway mapping primitives.

Implements the ADR-0005 explosion logic (multi-UniProt aptamers belong to
the union of pathways across constituent UniProt IDs; ungeneable aptamers
are routed to the ``unassigned`` node) on top of the KEGG/Reactome dumps
pinned by the pathway download (see ADR-0008).

The :func:`build_pathway_mask` API is fold-agnostic on purpose: the mapping
is a deterministic property of the analyte manifest plus the (pinned)
KEGG/Reactome catalogs. No subject-level signal enters this stage, so
fitting once over the full manifest is **not** a leakage violation — there
is nothing fold-specific to leak. The anti-leakage rule applies
to transformations that consume subject statistics (ComBat, scaling,
imputation), not to metadata joins.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import sparse

from tfm.utils.logging import get_logger

logger = get_logger(__name__)

# Identifier used for the synthetic "no pathway membership" latent node
# introduced by ADR-0005. Lives in the last column of the mask and as a
# dedicated row of ``pathway_meta``.
UNASSIGNED_NODE_ID: str = "unassigned"
UNASSIGNED_NODE_NAME: str = "Unassigned (no pathway membership)"
UNASSIGNED_SOURCE_DB: str = "unassigned"

# Source-database label per pathway identifier prefix. KEGG human pathway
# ids start with ``hsa`` and Reactome human ids start with ``R-HSA-``.
_KEGG_PREFIX: str = "hsa"
_REACTOME_PREFIX: str = "R-HSA-"

# Multi-valued manifest field separators (ADR-0005). The Cruchaga manifest
# uses ``|`` consistently but historical CSV deliveries sometimes use ``,``
# or whitespace; accept all three on parsing to remain robust.
_MULTI_FIELD_SPLIT_RE: re.Pattern[str] = re.compile(r"[|,\s]+")


class PathwayRecord(TypedDict):
    """Parsed entry of a pathway GMT file."""

    name: str
    source: str
    members: set[str]


@dataclass(frozen=True)
class CoverageStats:
    """Headline numbers consumed by ``reports/logs/pathway_coverage.txt``.

    Attributes:
        n_aptamers_total: Total aptamers in ``aptamer_meta``.
        n_aptamers_with_symbol: Aptamers whose resolved gene-symbol set is
            non-empty after :func:`_resolve_gene_symbols`.
        n_aptamers_in_any_pathway_pre_explosion: Aptamers that match ≥ 1
            pathway using only the explicit ``EntrezGeneSymbol`` field
            (no UniProt explosion, no HGNC fallback). Required by
            ADR-0005's "before vs after explosion" coverage report.
        n_aptamers_in_any_pathway_post_explosion: Aptamers that match
            ≥ 1 pathway after the full ADR-0005 resolution.
        n_aptamers_unassigned: Aptamers routed to the ``unassigned``
            node. Includes both ungeneable aptamers (no symbol at all)
            and aptamers whose symbols are not present in any retained
            pathway.
        n_pathways_input: Total pathways loaded from the GMT dumps.
        n_pathways_below_min_size: Pathways dropped for ``size_in_mask
            < min_size``.
        n_pathways_above_max_size: Pathways dropped for ``size_in_mask
            > max_size`` (0 when ``max_size`` is ``None``).
        n_pathways_kept: Pathways retained in the mask (excluding the
            ``unassigned`` column).
        min_size: The applied lower-bound threshold.
        max_size: The applied upper-bound threshold (``None`` means
            unbounded).
        pathways_per_aptamer: Stats on the row sums of the kept-pathway
            block of the mask (mean, median, p95, max). The
            ``unassigned`` column does not enter these stats.
        aptamers_per_pathway_prefilter: Stats on the column sums of the
            full pre-filter mask (mean, median, p95, p99, max).
        aptamers_per_pathway_postfilter: Same stats over the kept block.
        largest_pathways_prefilter: Top-10 ``(id, name, source, size)``
            before the min/max filter — surfaces the hierarchical
            Reactome parents the upper-bound filter is meant to handle.
        unassigned_targets_sample: Sample of ``Target`` strings for
            unassigned aptamers, for human-readable sanity inspection.
    """

    n_aptamers_total: int
    n_aptamers_with_symbol: int
    n_aptamers_in_any_pathway_pre_explosion: int
    n_aptamers_in_any_pathway_post_explosion: int
    n_aptamers_unassigned: int
    n_pathways_input: int
    n_pathways_below_min_size: int
    n_pathways_above_max_size: int
    n_pathways_kept: int
    min_size: int
    max_size: int | None
    pathways_per_aptamer: dict[str, float] = field(default_factory=dict)
    aptamers_per_pathway_prefilter: dict[str, float] = field(default_factory=dict)
    aptamers_per_pathway_postfilter: dict[str, float] = field(default_factory=dict)
    largest_pathways_prefilter: list[tuple[str, str, str, int]] = field(
        default_factory=list
    )
    unassigned_targets_sample: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# GMT parsing.
# ---------------------------------------------------------------------------


def _classify_source(pathway_id: str) -> str:
    """Map a pathway id to its source-DB label (``KEGG`` / ``Reactome``).

    Uses the canonical id prefixes baked in at download: KEGG human ids
    start with ``hsa`` and Reactome human ids start with ``R-HSA-``. Any
    other prefix is labelled ``Unknown`` rather than guessed, so a
    surprise input surfaces in the coverage report instead of silently
    mis-attributing the pathway.
    """
    if pathway_id.startswith(_REACTOME_PREFIX):
        return "Reactome"
    if pathway_id.startswith(_KEGG_PREFIX):
        return "KEGG"
    return "Unknown"


def _parse_gmt(path: Path) -> dict[str, PathwayRecord]:
    """Parse a GMT file into ``{pathway_id: {name, source, members}}``.

    GMT format (one pathway per row, tab-separated):

        ``pathway_id<TAB>name<TAB>gene_symbol1<TAB>gene_symbol2<TAB>...``

    Empty members and pure-whitespace fields are dropped. Duplicate
    pathway ids within a single GMT raise ``ValueError`` because the
    pathway download contract guarantees unique ids per source dump.
    Cross-dump collisions (KEGG/Reactome) cannot happen because the id
    prefixes are disjoint.

    Args:
        path: Absolute or relative path to a ``.gmt`` file.

    Returns:
        Mapping from pathway id to its parsed record.

    Raises:
        ValueError: On a duplicate pathway id within the dump.
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GMT file not found: {path}")

    out: dict[str, PathwayRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                logger.warning(
                    "GMT %s:%d skipped (fewer than 2 tab-separated fields).",
                    path,
                    line_no,
                )
                continue
            pathway_id = parts[0].strip()
            name = parts[1].strip()
            members = {
                token.strip()
                for token in parts[2:]
                if token is not None and token.strip()
            }
            if pathway_id in out:
                raise ValueError(
                    f"Duplicate pathway id {pathway_id!r} at {path}:{line_no}. "
                    "Pathway download contract is broken — investigate the dump."
                )
            out[pathway_id] = PathwayRecord(
                name=name,
                source=_classify_source(pathway_id),
                members=members,
            )
    logger.info("Parsed %d pathway(s) from %s", len(out), path)
    return out


def load_pathway_db(paths: list[Path]) -> dict[str, PathwayRecord]:
    """Parse and merge multiple GMT dumps into a single pathway dict.

    Convenience wrapper around :func:`_parse_gmt` for the common
    "KEGG + Reactome" call pattern. Pathway ids are guaranteed disjoint
    across the two sources by their id-prefix conventions; a collision
    would indicate a misclassified dump and raises ``ValueError``.

    Args:
        paths: Ordered list of GMT files to parse.

    Returns:
        Merged ``{pathway_id: PathwayRecord}`` dict.

    Raises:
        ValueError: If two dumps share a pathway id.
    """
    merged: dict[str, PathwayRecord] = {}
    for p in paths:
        parsed = _parse_gmt(p)
        overlap = set(parsed) & set(merged)
        if overlap:
            raise ValueError(
                f"Pathway id collision across GMT dumps: "
                f"{sorted(overlap)[:5]} (+{max(0, len(overlap) - 5)} more)."
            )
        merged.update(parsed)
    return merged


# ---------------------------------------------------------------------------
# Per-aptamer gene-symbol resolution (ADR-0005 explosion semantics).
# ---------------------------------------------------------------------------


def _split_multi_field(value: object) -> list[str]:
    """Split a manifest field on ``|`` / ``,`` / whitespace.

    Returns the list of non-empty tokens, preserving order (deterministic
    for downstream test stability). Handles ``None``, ``float('nan')``,
    and pandas-NA inputs as empty.
    """
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan" or text == "<NA>":
        return []
    return [tok for tok in _MULTI_FIELD_SPLIT_RE.split(text) if tok]


def _resolve_gene_symbols(
    uniprot_field: object,
    gene_symbol_field: object,
    id_mapping: Mapping[str, str],
) -> set[str]:
    """Resolve the gene-symbol set for one aptamer per ADR-0005.

    Implementation of the ADR-0005 explosion rule. For each aptamer the
    function:

    1. Tokenises ``uniprot_field`` on ``|``/``,``/whitespace and looks
       each token up in ``id_mapping`` (HGNC UniProt → gene-symbol table
       from the pathway download).
    2. Tokenises ``gene_symbol_field`` the same way and keeps every
       token as an already-resolved gene symbol.
    3. Unions both sets and returns it.

    Empty set is returned for aptamers that yield no gene symbol at all —
    the caller routes those to the ``unassigned`` node (the empty-set
    return is the leakage-free signal for "ungeneable", not a magic
    string).

    Args:
        uniprot_field: Value of the manifest ``UniProt`` column for one
            aptamer (may be ``None``, NaN, ``'P12345'`` or
            ``'P12345|Q67890'``).
        gene_symbol_field: Value of the manifest ``EntrezGeneSymbol``
            column (same shape variants as above).
        id_mapping: HGNC UniProt → primary gene-symbol mapping. A
            ``Mapping`` so unit tests can pass a plain dict; the script
            converts the parquet table to a dict at the call site.

    Returns:
        The union of explicit gene symbols and HGNC-resolved symbols.
        Empty if neither field yielded anything mappable.
    """
    symbols: set[str] = set()
    for token in _split_multi_field(gene_symbol_field):
        symbols.add(token)
    for token in _split_multi_field(uniprot_field):
        mapped = id_mapping.get(token)
        if mapped:
            symbols.add(mapped)
    return symbols


# ---------------------------------------------------------------------------
# Pathway mask construction.
# ---------------------------------------------------------------------------


def _summary_stats(values: np.ndarray) -> dict[str, float]:
    """Return ``{mean, median, p95, max}`` (empty input → all zeros)."""
    if values.size == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _extended_summary_stats(values: np.ndarray) -> dict[str, float]:
    """As :func:`_summary_stats` plus the ``p75``/``p90``/``p99`` quantiles.

    Used for the aptamers-per-pathway distributions where ADR-0008's
    Consequences (re: hierarchical Reactome parents) calls for a finer
    look at the upper tail when deciding the ADR-0015 cap.
    """
    base = _summary_stats(values)
    if values.size == 0:
        base.update({"p75": 0.0, "p90": 0.0, "p99": 0.0})
        return base
    base["p75"] = float(np.percentile(values, 75))
    base["p90"] = float(np.percentile(values, 90))
    base["p99"] = float(np.percentile(values, 99))
    return base


def build_pathway_mask(
    aptamer_meta: pd.DataFrame,
    pathway_db: Mapping[str, PathwayRecord],
    *,
    id_mapping: Mapping[str, str],
    min_size: int = 5,
    max_size: int | None = None,
) -> tuple[sparse.csr_matrix, pd.DataFrame, CoverageStats]:
    """Build the protein × pathway connectivity mask for the Pathway-AE.

    Fold-agnostic on purpose: the mapping is a deterministic property of
    the analyte manifest plus the (pinned) KEGG/Reactome catalog. No
    subject-level signal enters this stage, so fitting once over the full
    manifest is *not* a leakage violation — there is nothing fold-specific
    to leak. See module docstring.

    Algorithm (ADR-0005 + ADR-0008):

    1. For each aptamer, compute its resolved gene-symbol set via
       :func:`_resolve_gene_symbols` (UniProt-HGNC fallback unioned with
       explicit ``EntrezGeneSymbol`` tokens). Aptamers with an empty
       resolved set are flagged "ungeneable".
    2. Build the full mask: cell ``[i, p] == 1`` iff aptamer ``i``'s
       resolved symbol set intersects pathway ``p``'s member set.
    3. Drop pathways with ``size_in_mask < min_size`` or
       (when ``max_size is not None``) ``size_in_mask > max_size``.
    4. Append a synthetic ``unassigned`` column whose cell is ``1`` iff
       the aptamer is ungeneable OR has zero mapped pathways among the
       kept pathways. This guarantees ``mask.sum(axis=1) >= 1`` for
       every aptamer (no orphan rows).

    Args:
        aptamer_meta: SeqId-indexed manifest, must carry ``UniProt``,
            ``EntrezGeneSymbol``, and ``Target`` columns. Row order is
            preserved as the mask row order.
        pathway_db: Pathway dict produced by :func:`_parse_gmt` (or
            :func:`load_pathway_db` for the KEGG+Reactome union).
        id_mapping: HGNC UniProt → gene-symbol dict. The caller is
            responsible for converting the downloaded parquet to dict
            form (deduplication is the caller's responsibility — the
            downloaded dump is unique per UniProt by contract).
        min_size: Lower-bound on ``size_in_mask`` per pathway (default
            5; ADR-0015).
        max_size: Upper-bound on ``size_in_mask`` per pathway. ``None``
            disables the cap — used during the ADR-0015 evidence-gathering
            run; production uses the value pinned in ADR-0015.

    Returns:
        ``(mask, pathway_meta, coverage)`` where:

        * ``mask`` is a CSR sparse matrix of shape
          ``(n_aptamers, n_pathways_kept + 1)`` with ``dtype=int8``. The
          last column is the ``unassigned`` node.
        * ``pathway_meta`` is a DataFrame with one row per kept pathway
          plus a synthetic row for ``unassigned``, indexed by
          ``pathway_id`` and carrying ``name``, ``source_db``,
          ``size_in_mask``, ``original_size``, ``category``.
        * ``coverage`` is a :class:`CoverageStats` snapshot consumed by
          the pathway-mapping coverage report.

    Raises:
        ValueError: If ``aptamer_meta`` is missing a required column, if
            ``min_size < 1``, or if ``max_size is not None`` and
            ``max_size < min_size``.
    """
    for col in ("UniProt", "EntrezGeneSymbol", "Target"):
        if col not in aptamer_meta.columns:
            raise ValueError(f"aptamer_meta is missing required column {col!r}.")
    if min_size < 1:
        raise ValueError(f"min_size must be >= 1; got {min_size}.")
    if max_size is not None and max_size < min_size:
        raise ValueError(f"max_size ({max_size}) must be >= min_size ({min_size}).")

    n_aptamers = len(aptamer_meta)
    pathway_ids: list[str] = list(pathway_db.keys())
    n_pathways_input = len(pathway_ids)
    pathway_members: list[set[str]] = [
        pathway_db[pid]["members"] for pid in pathway_ids
    ]

    # ------------------------------------------------------------------
    # Per-aptamer resolved symbol sets (ADR-0005 explosion).
    # ------------------------------------------------------------------
    uniprot_col = aptamer_meta["UniProt"]
    symbol_col = aptamer_meta["EntrezGeneSymbol"]
    target_col = aptamer_meta["Target"]

    resolved_symbols: list[set[str]] = []
    explicit_only_symbols: list[set[str]] = []
    for uniprot_val, symbol_val in zip(uniprot_col, symbol_col, strict=True):
        explicit = {tok for tok in _split_multi_field(symbol_val)}
        explicit_only_symbols.append(explicit)
        resolved_symbols.append(
            _resolve_gene_symbols(uniprot_val, symbol_val, id_mapping)
        )

    n_with_symbol = sum(1 for s in resolved_symbols if s)
    n_ungeneable = n_aptamers - n_with_symbol

    # ------------------------------------------------------------------
    # Sparse full mask construction.
    # ------------------------------------------------------------------
    rows: list[int] = []
    cols: list[int] = []
    pre_explosion_membership_flag = np.zeros(n_aptamers, dtype=bool)
    post_explosion_membership_flag_pre_filter = np.zeros(n_aptamers, dtype=bool)

    for i, symbols in enumerate(resolved_symbols):
        if not symbols:
            continue
        explicit = explicit_only_symbols[i]
        for j, member_set in enumerate(pathway_members):
            if symbols & member_set:
                rows.append(i)
                cols.append(j)
                post_explosion_membership_flag_pre_filter[i] = True
                if explicit & member_set:
                    pre_explosion_membership_flag[i] = True

    data = np.ones(len(rows), dtype=np.int8)
    full_mask = sparse.coo_matrix(
        (data, (rows, cols)),
        shape=(n_aptamers, n_pathways_input),
        dtype=np.int8,
    ).tocsr()

    # ------------------------------------------------------------------
    # Per-pathway size and min/max filter.
    # ------------------------------------------------------------------
    aptamers_per_pathway_full = np.asarray(full_mask.sum(axis=0)).ravel().astype(int)
    original_sizes = np.array(
        [len(pathway_members[j]) for j in range(n_pathways_input)], dtype=int
    )

    below_min_mask = aptamers_per_pathway_full < min_size
    if max_size is None:
        above_max_mask = np.zeros(n_pathways_input, dtype=bool)
    else:
        above_max_mask = aptamers_per_pathway_full > max_size
    keep_mask = ~(below_min_mask | above_max_mask)

    n_below = int(below_min_mask.sum())
    n_above = int(above_max_mask.sum())
    n_kept = int(keep_mask.sum())

    kept_idx = np.flatnonzero(keep_mask)
    kept_block = full_mask[:, kept_idx].tocsr()

    # ------------------------------------------------------------------
    # Unassigned column.
    # ------------------------------------------------------------------
    kept_row_sums = np.asarray(kept_block.sum(axis=1)).ravel().astype(int)
    unassigned_flag = kept_row_sums == 0
    unassigned_rows = np.flatnonzero(unassigned_flag)
    unassigned_col = sparse.csr_matrix(
        (
            np.ones(unassigned_rows.size, dtype=np.int8),
            (unassigned_rows, np.zeros(unassigned_rows.size, dtype=int)),
        ),
        shape=(n_aptamers, 1),
        dtype=np.int8,
    )
    final_mask = sparse.hstack([kept_block, unassigned_col], format="csr").astype(
        np.int8
    )

    # ------------------------------------------------------------------
    # pathway_meta DataFrame.
    # ------------------------------------------------------------------
    rows_meta: list[dict[str, object]] = []
    for j in kept_idx:
        pid = pathway_ids[j]
        rec = pathway_db[pid]
        rows_meta.append(
            {
                "pathway_id": pid,
                "name": rec["name"],
                "source_db": rec["source"],
                "size_in_mask": int(aptamers_per_pathway_full[j]),
                "original_size": int(original_sizes[j]),
                "category": pd.NA,
            }
        )
    rows_meta.append(
        {
            "pathway_id": UNASSIGNED_NODE_ID,
            "name": UNASSIGNED_NODE_NAME,
            "source_db": UNASSIGNED_SOURCE_DB,
            "size_in_mask": int(unassigned_rows.size),
            "original_size": int(unassigned_rows.size),
            "category": pd.NA,
        }
    )
    pathway_meta = pd.DataFrame(rows_meta).set_index("pathway_id")

    # ------------------------------------------------------------------
    # Coverage stats.
    # ------------------------------------------------------------------
    kept_block_row_sums = np.asarray(kept_block.sum(axis=1)).ravel().astype(int)
    has_kept_pathway_mask = kept_block_row_sums > 0
    pathways_per_aptamer_kept = kept_block_row_sums[has_kept_pathway_mask]

    aptamers_per_pathway_post = aptamers_per_pathway_full[kept_idx]

    unassigned_targets_sample = [
        str(t) for t in target_col.iloc[unassigned_rows[:25]].tolist() if pd.notna(t)
    ]

    largest_pre_filter_order = np.argsort(-aptamers_per_pathway_full)
    largest_pathways: list[tuple[str, str, str, int]] = []
    for j in largest_pre_filter_order[:10]:
        pid = pathway_ids[j]
        rec = pathway_db[pid]
        largest_pathways.append(
            (pid, rec["name"], rec["source"], int(aptamers_per_pathway_full[j]))
        )

    coverage = CoverageStats(
        n_aptamers_total=n_aptamers,
        n_aptamers_with_symbol=n_with_symbol,
        n_aptamers_in_any_pathway_pre_explosion=int(
            pre_explosion_membership_flag.sum()
        ),
        n_aptamers_in_any_pathway_post_explosion=int(
            post_explosion_membership_flag_pre_filter.sum()
        ),
        n_aptamers_unassigned=int(unassigned_rows.size),
        n_pathways_input=n_pathways_input,
        n_pathways_below_min_size=n_below,
        n_pathways_above_max_size=n_above,
        n_pathways_kept=n_kept,
        min_size=min_size,
        max_size=max_size,
        pathways_per_aptamer=_summary_stats(pathways_per_aptamer_kept),
        aptamers_per_pathway_prefilter=_extended_summary_stats(
            aptamers_per_pathway_full
        ),
        aptamers_per_pathway_postfilter=_extended_summary_stats(
            aptamers_per_pathway_post
        ),
        largest_pathways_prefilter=largest_pathways,
        unassigned_targets_sample=unassigned_targets_sample,
    )

    logger.info(
        "build_pathway_mask: n_aptamers=%d, n_pathways_input=%d, "
        "kept=%d (dropped %d < min_size=%d, %d > max_size=%s), "
        "n_unassigned=%d, n_ungeneable=%d",
        n_aptamers,
        n_pathways_input,
        n_kept,
        n_below,
        min_size,
        n_above,
        "inf" if max_size is None else max_size,
        unassigned_rows.size,
        n_ungeneable,
    )
    return final_mask, pathway_meta, coverage
