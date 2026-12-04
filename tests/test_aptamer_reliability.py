"""Tests for the reliable-aptamer list (a preregistered sensitivity).

The functions are checked on tiny workbooks built here with the standard
library; ``test_real_reliable_aptamers`` reads the downloaded supplement of
Puerta et al. (2025) and skips when it is absent (it is not versioned).
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from tfm.data.aptamer_reliability import (
    match_panel,
    read_xlsx_sheet,
    reliability_table,
    reliable_seqids,
    restricted_mask_summary,
    seqid_list_bytes,
    seqid_list_sha256,
)
from tfm.utils.io import project_root

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"

Cells = list[list[object]]


def _col(j: int) -> str:
    letters = ""
    j += 1
    while j:
        j, rem = divmod(j - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _sheet_xml(rows: Cells, shared: list[str], *, inline_col: int | None) -> str:
    out = []
    for i, row in enumerate(rows, start=1):
        if not row:
            continue  # absent row: the reader must pad it
        cells = []
        for j, value in enumerate(row):
            ref = f"{_col(j)}{i}"
            if value is None:
                continue  # empty cell
            if isinstance(value, str) and j == inline_col:
                cells.append(
                    f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
                )
            elif isinstance(value, str):
                if value not in shared:
                    shared.append(value)
                cells.append(f'<c r="{ref}" t="s"><v>{shared.index(value)}</v></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
        out.append(f'<row r="{i}">{"".join(cells)}</row>')
    return (
        f'<worksheet xmlns="{_MAIN}"><sheetData>{"".join(out)}</sheetData></worksheet>'
    )


def _xlsx_bytes(sheets: dict[str, Cells], *, inline_col: int | None = None) -> bytes:
    """A minimal .xlsx with shared strings, numbers and inline strings."""
    shared: list[str] = []
    sheet_xml = [
        _sheet_xml(rows, shared, inline_col=inline_col) for rows in sheets.values()
    ]
    workbook = "".join(
        f'<sheet name="{escape(name)}" sheetId="{k}" r:id="rId{k}"/>'
        for k, name in enumerate(sheets, start=1)
    )
    rels = "".join(
        f'<Relationship Id="rId{k}" Target="worksheets/sheet{k}.xml" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/worksheet"/>'
        for k in range(1, len(sheets) + 1)
    )
    # Rich text run in the first shared string, as Excel writes formatted text.
    si = "".join(
        (
            f"<si><r><t>{escape(s[:2])}</t></r><r><t>{escape(s[2:])}</t></r></si>"
            if k == 0 and len(s) > 2
            else f"<si><t>{escape(s)}</t></si>"
        )
        for k, s in enumerate(shared)
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{_MAIN}" xmlns:r="{_REL}"><sheets>{workbook}</sheets>'
            "</workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{_PKG}">{rels}</Relationships>',
        )
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{_MAIN}">{si}</sst>')
        for k, xml in enumerate(sheet_xml, start=1):
            z.writestr(f"xl/worksheets/sheet{k}.xml", xml)
    return buf.getvalue()


def _supp_table_rows(data: Cells) -> Cells:
    """Rows shaped like Supplementary Table 1 of Puerta et al. (2025)."""
    groups: list[object] = [None, None, "Intra-correlation (SOMAscanA vs SOMAscanB)"]
    groups += [None, None, "Inter-correlation (SOMAscanA vs Olink Explore)", None]
    header: list[object] = [
        "AptName",
        "SeqId",
        "Spearman rho ",
        "P-value",
        "Score",
        "Spearman rho ",
        "Score",
        "Single Correlation Score",
    ]
    return [["Supplementary Table 1. Title"], [None], groups, header, *data]


# Synthetic table: S1 twice (two Olink analytes), S2 at rho = 0.5 exactly
# (inclusive), S3 just below, S4 without an Olink analyte (score A), S5 with a
# blank rho, S6 poor.
_DATA: Cells = [
    ["seq.1.1", "1-1", 0.9, 0.0, "GOOD", 0.7, "GOOD", 1],
    ["seq.1.1", "1-1", 0.9, 0.0, "GOOD", 0.1, "POOR", 3],
    ["seq.2.2", "2-2", 0.5, 0.0, "GOOD", 0.4, "MODERATE", "2"],
    ["seq.3.3", "3-3", 0.4999, 0.0, "MODERATE", 0.6, "GOOD", 4],
    ["seq.4.4", "4-4", 0.8, 0.0, "GOOD", None, None, "A"],
    ["seq.5.5", "5-5", None, None, None, None, None, "C"],
    ["seq.6.6", "6-6", 0.1, 0.0, "POOR", 0.0, "POOR", "C"],
]


def test_read_xlsx_sheet_types_gaps_and_rich_text(tmp_path: Path) -> None:
    rows: Cells = [["ab cd", None, 1.5], [], [None, "x", 3]]
    path = tmp_path / "book.xlsx"
    path.write_bytes(_xlsx_bytes({"Other": [["z"]], "Data": rows}, inline_col=1))
    got = read_xlsx_sheet(path, "Data")
    # Rich-text shared string joined; empty cell None; numbers as stored text;
    # the absent row 2 padded as []; the inline string read.
    assert got == [["ab cd", None, "1.5"], [], [None, "x", "3"]]
    with pytest.raises(ValueError, match="not found"):
        read_xlsx_sheet(path, "Missing")


def test_reliability_table_and_criterion() -> None:
    rows = read_xlsx_sheet(io.BytesIO(_xlsx_bytes({"T": _supp_table_rows(_DATA)})), "T")
    table = reliability_table(rows)
    assert list(table["seq_id"]) == ["1-1", "1-1", "2-2", "3-3", "4-4", "5-5", "6-6"]
    # The intra block's own rho and Score are read, not the inter-platform ones.
    assert table["intra_rho"].iloc[3] == pytest.approx(0.4999)
    assert table["intra_category"].iloc[3] == "MODERATE"
    assert list(table["single_score"]) == ["1", "3", "2", "4", "A", "C", "C"]

    reliable, audit = reliable_seqids(table)
    assert reliable == ["1-1", "2-2", "4-4"]
    assert audit == {
        "n_rows": 7,
        "n_seqids": 6,
        "n_rows_reliable": 4,
        "n_reliable": 3,
        "n_rho_missing": 1,
        "n_category_mismatch": 0,
        "n_score_mismatch": 0,
    }


def test_reliable_seqids_flags_disagreements() -> None:
    table = pd.DataFrame(
        {
            "seq_id": ["1-1", "2-2"],
            "intra_rho": [0.6, 0.2],
            "intra_category": ["MODERATE", "POOR"],  # label disagrees with rho
            "single_score": ["1", "9"],
        }
    )
    _, audit = reliable_seqids(table)
    assert audit["n_category_mismatch"] == 1
    assert audit["n_score_mismatch"] == 0

    split = pd.DataFrame(
        {
            "seq_id": ["1-1", "1-1"],
            "intra_rho": [0.6, 0.2],
            "intra_category": ["GOOD", "POOR"],
            "single_score": ["1", "9"],
        }
    )
    with pytest.raises(ValueError, match="disagree"):
        reliable_seqids(split)


def test_reliability_table_requires_header() -> None:
    with pytest.raises(ValueError, match="Header row"):
        reliability_table([["title"], ["SeqId", "something"]])


def test_match_panel_order_and_absent_aptamers() -> None:
    panel = ["9-9", "4-4", "1-1", "7-7"]
    kept, audit = match_panel(
        panel, ["1-1", "2-2", "4-4", "9-9"], ["2-2", "4-4", "1-1"]
    )
    assert kept == ["4-4", "1-1"]  # panel order; 7-7 absent -> not reliable
    assert audit == {
        "n_panel": 4,
        "n_panel_in_source": 3,
        "n_panel_absent_from_source": 1,
        "n_reliable_source": 3,
        "n_reliable_in_panel": 2,
        "n_reliable_not_in_panel": 1,
    }
    with pytest.raises(ValueError, match="duplicated"):
        match_panel(["1-1", "1-1"], [], [])


def test_restricted_mask_summary() -> None:
    # 6 proteins x 3 nodes; protein 5 unassigned.
    mask = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 0, 1],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0],
        ],
        dtype=bool,
    )
    keep = np.array([True, True, True, True, False, True])
    got = restricted_mask_summary(sp.csr_matrix(mask), keep, min_node_size=2)
    # Node sizes after the restriction: 3, 2, 1 -> nodes 0 and 1 kept; protein
    # 2 keeps node 0, so nobody is left without a node.
    assert got["n_kept_proteins"] == 5
    assert got["n_kept_assigned"] == 4
    assert got["n_kept_unassigned"] == 1
    assert got["n_nodes_kept"] == 2
    assert got["median_kept_node_size"] == 2.5
    assert got["n_connections_kept"] == 5
    assert got["n_assigned_left_without_node"] == 0
    got3 = restricted_mask_summary(mask, keep, min_node_size=3)
    assert got3["n_nodes_kept"] == 1
    assert got3["n_assigned_left_without_node"] == 1  # protein 3 lost node 1
    with pytest.raises(ValueError, match="keep_rows"):
        restricted_mask_summary(mask, keep[:-1], min_node_size=2)


def test_seqid_list_fingerprint() -> None:
    assert seqid_list_bytes(["1-1", "2-2"]) == b"1-1\n2-2\n"
    assert (
        seqid_list_sha256(["1-1", "2-2"]) == hashlib.sha256(b"1-1\n2-2\n").hexdigest()
    )
    assert seqid_list_sha256(["2-2", "1-1"]) != seqid_list_sha256(["1-1", "2-2"])


def test_real_reliable_aptamers() -> None:
    """The downloaded supplement gives the paper's counts (skips without it)."""
    root = project_root()
    workbook = root / "data/external/aptamer_reliability/20230626_Tables_v12.xlsx"
    meta = root / "data/interim/aptamer_meta.parquet"
    if not (workbook.exists() and meta.exists()):
        pytest.skip("Supplement of Puerta et al. (2025) or aptamer manifest absent.")
    table = reliability_table(read_xlsx_sheet(workbook, "Supplementary Table 1"))
    reliable, audit = reliable_seqids(table)
    assert audit["n_reliable"] == 2428  # paper, Sections 2.4.1 and 2.4.3
    assert audit["n_rows_reliable"] == 2434  # paper, Table 2 (aptamer-Olink rows)
    assert audit["n_category_mismatch"] == 0
    assert audit["n_score_mismatch"] == 0
    panel = pd.read_parquet(meta).index.astype(str).tolist()
    kept, panel_audit = match_panel(panel, table["seq_id"], reliable)
    assert panel_audit["n_panel_absent_from_source"] == 0
    assert seqid_list_sha256(kept) == (
        "cf0ae997a3acbf77fc7f8b677bab271f91bca8d26864eda8db498cdb684719e3"
    )
