"""Reliable SomaScan aptamers in CSF, from Puerta et al. (2025).

Preregistered sensitivity 3 (ADR-0025 item 7.4) repeats H1 with only the
aptamers measured reliably in CSF. The list
comes from Supplementary Table 1 of Puerta et al. (2025), *Int. J. Mol. Sci.*
26(1):286, doi 10.3390/ijms26010286: one row per SomaScan aptamer and Olink
analyte pair, with the intra-platform Spearman correlation between two
SomaScan 7K v4.1 experiments on the same CSF samples. An aptamer is
**reliable** if that correlation is rho >= 0.5 (the paper's "GOOD" category,
its reproducibility scores 1-3 and A; 2,428 aptamers in the paper).

Metadata only: no patient data of this study and no outcome are read. The
association columns of the supplement (Aβ42, p-tau, MMSE, … in the ACE
cohort) are never used.

The supplement is an ``.xlsx`` workbook and the environment has no
spreadsheet reader, so :func:`read_xlsx_sheet` reads one sheet with the
standard library (zip + XML) instead of adding a dependency.
"""

from __future__ import annotations

import hashlib
import math
import re
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import IO
from xml.etree import ElementTree as ET

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

__all__ = [
    "INTRA_GROUP_PREFIX",
    "MIN_RHO",
    "RELIABLE_SCORES",
    "match_panel",
    "read_xlsx_sheet",
    "reliability_table",
    "reliable_seqids",
    "restricted_mask_summary",
    "seqid_list_bytes",
    "seqid_list_sha256",
]

#: Threshold of the "GOOD" category (Puerta et al. 2025, Methods 4.8).
MIN_RHO: float = 0.5
#: Single Correlation Scores whose intra-platform category is GOOD (Table 2
#: of the paper): 1-3 (also measured by Olink) and A (no Olink analyte).
RELIABLE_SCORES: frozenset[str] = frozenset({"1", "2", "3", "A"})
#: Start of the group header above the intra-platform columns.
INTRA_GROUP_PREFIX: str = "Intra-correlation"

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_CELL_REF = re.compile(r"^([A-Z]+)(\d+)$")

Row = list[str | None]


# -----------------------------------------------------------------------------
# Reading one sheet of an .xlsx workbook
# -----------------------------------------------------------------------------


def _column_index(letters: str) -> int:
    """0-based column index of a spreadsheet column name (``A`` → 0)."""
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def _text_of(element: ET.Element) -> str:
    """Concatenated text of every ``<t>`` below an element (rich text runs)."""
    return "".join(t.text or "" for t in element.iter(f"{_MAIN}t"))


def _sheet_member(book: zipfile.ZipFile, sheet_name: str) -> str:
    """Zip member that holds the worksheet called ``sheet_name``."""
    workbook = ET.fromstring(book.read("xl/workbook.xml"))
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    targets = {
        rel.get("Id"): rel.get("Target", "") for rel in rels.iter(f"{_PKG}Relationship")
    }
    names = []
    for sheet in workbook.iter(f"{_MAIN}sheet"):
        name = sheet.get("name")
        names.append(name)
        if name == sheet_name:
            target = targets[sheet.get(f"{_REL}id")].lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"
    raise ValueError(f"Sheet {sheet_name!r} not found; the workbook has {names}.")


def read_xlsx_sheet(source: Path | IO[bytes], sheet_name: str) -> list[Row]:
    """Read one worksheet of an ``.xlsx`` file as rows of strings.

    Every cell comes back as its stored text: shared and inline strings as
    written, numbers in their stored decimal form (``"0.5"``), booleans as
    ``"0"``/``"1"``. Empty cells are ``None``. Row ``i`` of the result is
    spreadsheet row ``i + 1``; rows absent from the file are empty lists, and
    each row is as long as its last non-empty cell.

    Args:
        source: Path or binary file object of the workbook.
        sheet_name: Name of the worksheet tab.

    Returns:
        The rows of the sheet.

    Raises:
        ValueError: If the sheet does not exist or a cell reference is
            malformed.
    """
    with zipfile.ZipFile(source) as book:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = [_text_of(si) for si in root.iter(f"{_MAIN}si")]
        sheet = ET.fromstring(book.read(_sheet_member(book, sheet_name)))

    rows: list[Row] = []
    for row in sheet.iter(f"{_MAIN}row"):
        cells: dict[int, str | None] = {}
        row_number = int(row.get("r", len(rows) + 1))
        for cell in row.iter(f"{_MAIN}c"):
            match = _CELL_REF.match(cell.get("r", ""))
            if match is None:
                raise ValueError(f"Malformed cell reference {cell.get('r')!r}.")
            kind = cell.get("t")
            value = cell.find(f"{_MAIN}v")
            if kind == "s" and value is not None and value.text is not None:
                text: str | None = shared[int(value.text)]
            elif kind == "inlineStr":
                text = _text_of(cell)
            else:
                text = value.text if value is not None else None
            cells[_column_index(match.group(1))] = text
        while len(rows) < row_number - 1:
            rows.append([])
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(i) for i in range(width)])
    return rows


# -----------------------------------------------------------------------------
# Supplementary Table 1 of Puerta et al. (2025)
# -----------------------------------------------------------------------------


def _clean(value: str | None) -> str:
    return "" if value is None else value.strip()


def _normalize_score(value: str | None) -> str:
    """``"1"``, ``"1.0"`` and ``" 1 "`` → ``"1"``; letters stay upper-case."""
    text = _clean(value).upper()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _to_float(value: str | None) -> float:
    text = _clean(value)
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def reliability_table(rows: Sequence[Row]) -> pd.DataFrame:
    """Per-row reliability columns of Supplementary Table 1.

    The header row is the first row that holds both ``SeqId`` and
    ``Single Correlation Score``; the row above it carries the group labels,
    and the intra-platform block is the group starting with
    :data:`INTRA_GROUP_PREFIX`. Inside that block the first ``Spearman rho``
    and the first ``Score`` columns are taken.

    Args:
        rows: Output of :func:`read_xlsx_sheet` for the sheet.

    Returns:
        One row per data row with a SeqId: ``seq_id`` (str), ``intra_rho``
        (float, NaN if blank), ``intra_category`` (upper-case) and
        ``single_score`` (``"1"`` … ``"9"``, ``"A"`` … ``"C"``).

    Raises:
        ValueError: If the header, the intra-platform block or one of its
            columns cannot be found.
    """
    header_idx = next(
        (
            i
            for i, row in enumerate(rows)
            if {"SeqId", "Single Correlation Score"} <= {_clean(c) for c in row}
        ),
        None,
    )
    if header_idx is None or header_idx == 0:
        raise ValueError(
            "Header row with 'SeqId' and 'Single Correlation Score' not found."
        )
    header = [_clean(c) for c in rows[header_idx]]
    groups = [_clean(c) for c in rows[header_idx - 1]]
    intra_start = next(
        (j for j, g in enumerate(groups) if g.startswith(INTRA_GROUP_PREFIX)), None
    )
    if intra_start is None:
        raise ValueError(f"No group header starting with {INTRA_GROUP_PREFIX!r}.")
    rho_col = next(
        (j for j in range(intra_start, len(header)) if header[j] == "Spearman rho"),
        None,
    )
    score_col = next(
        (j for j in range(intra_start, len(header)) if header[j] == "Score"), None
    )
    if rho_col is None or score_col is None:
        raise ValueError("The intra-platform block lacks 'Spearman rho' or 'Score'.")
    seq_col = header.index("SeqId")
    single_col = header.index("Single Correlation Score")

    def cell(row: Row, j: int) -> str | None:
        return row[j] if j < len(row) else None

    records = []
    for row in rows[header_idx + 1 :]:
        seq_id = _clean(cell(row, seq_col))
        if not seq_id:
            continue
        records.append(
            {
                "seq_id": seq_id,
                "intra_rho": _to_float(cell(row, rho_col)),
                "intra_category": _clean(cell(row, score_col)).upper(),
                "single_score": _normalize_score(cell(row, single_col)),
            }
        )
    return pd.DataFrame.from_records(
        records, columns=["seq_id", "intra_rho", "intra_category", "single_score"]
    )


def reliable_seqids(
    table: pd.DataFrame, *, min_rho: float = MIN_RHO
) -> tuple[list[str], dict[str, int]]:
    """Aptamers with intra-platform Spearman rho >= ``min_rho``.

    The rule uses the correlation itself; the paper's category and score are
    only cross-checked and counted. An aptamer appears once per matched Olink
    analyte, and all its rows must agree.

    Args:
        table: Output of :func:`reliability_table`.
        min_rho: Threshold (the paper's GOOD category: 0.5, inclusive).

    Returns:
        The reliable SeqIds, sorted, and an audit of counts: ``n_rows``,
        ``n_seqids``, ``n_rows_reliable``, ``n_reliable``, ``n_rho_missing``,
        ``n_category_mismatch`` (rows whose GOOD label disagrees with the
        threshold), ``n_score_mismatch`` (rows whose score in
        :data:`RELIABLE_SCORES` disagrees with it).

    Raises:
        ValueError: If the rows of one SeqId disagree on reliability.
    """
    rho = table["intra_rho"].astype(float)
    row_reliable = rho.ge(min_rho) & rho.notna()
    per_seqid = row_reliable.groupby(table["seq_id"]).agg(["min", "max"])
    inconsistent = per_seqid["min"] != per_seqid["max"]
    if bool(inconsistent.any()):
        raise ValueError(
            f"{int(inconsistent.sum())} SeqIds have rows that disagree on reliability."
        )
    reliable = sorted(per_seqid.index[per_seqid["max"]].astype(str))
    audit = {
        "n_rows": len(table),
        "n_seqids": int(table["seq_id"].nunique()),
        "n_rows_reliable": int(row_reliable.sum()),
        "n_reliable": len(reliable),
        "n_rho_missing": int(rho.isna().sum()),
        "n_category_mismatch": int(
            ((table["intra_category"] == "GOOD") != row_reliable).sum()
        ),
        "n_score_mismatch": int(
            (table["single_score"].isin(RELIABLE_SCORES) != row_reliable).sum()
        ),
    }
    return reliable, audit


def match_panel(
    panel_seqids: Sequence[str],
    source_seqids: Iterable[str],
    reliable: Iterable[str],
) -> tuple[list[str], dict[str, int]]:
    """Restrict the reliable list to this study's aptamer panel.

    An aptamer of the panel that is absent from the source table counts as
    not reliable.

    Args:
        panel_seqids: SeqIds of this study, in the column order of
            ``somascan_log2.parquet`` (``aptamer_meta.parquet`` index).
        source_seqids: Every SeqId of the source table.
        reliable: Reliable SeqIds of the source (:func:`reliable_seqids`).

    Returns:
        The reliable SeqIds of the panel, in panel order, and the counts
        ``n_panel``, ``n_panel_in_source``, ``n_panel_absent_from_source``,
        ``n_reliable_source``, ``n_reliable_in_panel`` and
        ``n_reliable_not_in_panel``.

    Raises:
        ValueError: If the panel holds duplicated SeqIds.
    """
    panel = [str(s) for s in panel_seqids]
    if len(set(panel)) != len(panel):
        raise ValueError("The panel holds duplicated SeqIds.")
    source = {str(s) for s in source_seqids}
    reliable_set = {str(s) for s in reliable}
    panel_set = set(panel)
    kept = [s for s in panel if s in reliable_set]
    audit = {
        "n_panel": len(panel),
        "n_panel_in_source": len(panel_set & source),
        "n_panel_absent_from_source": len(panel_set - source),
        "n_reliable_source": len(reliable_set),
        "n_reliable_in_panel": len(kept),
        "n_reliable_not_in_panel": len(reliable_set - panel_set),
    }
    return kept, audit


def restricted_mask_summary(
    mask: sp.spmatrix | npt.NDArray[np.bool_],
    keep_rows: npt.NDArray[np.bool_],
    min_node_size: int,
) -> dict[str, float]:
    """What keeping only some proteins does to a protein × node mask.

    Descriptive only (the sensitivity analysis builds the restricted mask and
    its permutations): nodes keep the retained proteins and are dropped when
    fewer than ``min_node_size`` remain.

    Args:
        mask: Boolean proteins × nodes matrix (dense or sparse).
        keep_rows: Boolean vector, one entry per protein (row).
        min_node_size: Smallest node size kept.

    Returns:
        ``n_kept_proteins``, ``n_kept_assigned`` (retained proteins with at
        least one node in the full mask), ``n_kept_unassigned`` (retained
        proteins of the dense block), ``n_nodes``, ``n_nodes_kept``,
        ``median_kept_node_size``, ``min_kept_node_size``,
        ``max_kept_node_size``, ``n_connections_kept`` and
        ``n_assigned_left_without_node`` (retained assigned proteins whose
        every node is dropped).

    Raises:
        ValueError: If ``keep_rows`` does not match the number of rows.
    """
    m = sp.csr_matrix(mask, dtype=bool)
    keep = np.asarray(keep_rows, dtype=bool)
    if keep.shape != (m.shape[0],):
        raise ValueError(f"keep_rows has shape {keep.shape}, mask {m.shape}.")
    assigned = np.asarray(m.sum(axis=1)).ravel() > 0
    restricted = m[keep]
    sizes = np.asarray(restricted.sum(axis=0)).ravel()
    node_kept = sizes >= min_node_size
    covered = np.asarray(m[:, node_kept].sum(axis=1)).ravel() > 0
    kept_sizes = sizes[node_kept]
    return {
        "n_kept_proteins": float(keep.sum()),
        "n_kept_assigned": float((keep & assigned).sum()),
        "n_kept_unassigned": float((keep & ~assigned).sum()),
        "n_nodes": float(m.shape[1]),
        "n_nodes_kept": float(node_kept.sum()),
        "median_kept_node_size": (
            float(np.median(kept_sizes)) if kept_sizes.size else math.nan
        ),
        "min_kept_node_size": float(kept_sizes.min()) if kept_sizes.size else math.nan,
        "max_kept_node_size": float(kept_sizes.max()) if kept_sizes.size else math.nan,
        "n_connections_kept": float(restricted[:, node_kept].sum()),
        "n_assigned_left_without_node": float((keep & assigned & ~covered).sum()),
    }


def seqid_list_bytes(seqids: Sequence[str]) -> bytes:
    """The list as UTF-8 text, one SeqId per line, ``\\n`` endings."""
    return "".join(f"{s}\n" for s in seqids).encode("utf-8")


def seqid_list_sha256(seqids: Sequence[str]) -> str:
    """sha256 of :func:`seqid_list_bytes`: the fingerprint preregistered."""
    return hashlib.sha256(seqid_list_bytes(seqids)).hexdigest()
