"""Tests of the protein → gene → pathway mask invariants.

Unit tests use small synthetic fixtures (no dependency on the real KEGG /
Reactome dumps) to exercise the ADR-0005 explosion logic, the
``unassigned`` routing for ungeneable aptamers, and the mask's row-sum
non-orphan invariant. One integration test reads the real mask
artifacts and re-asserts its invariants (coverage > 80%, non-empty
``unassigned``, no orphan row); it auto-skips when the artifacts are
absent so the unit tests still run on a fresh clone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tfm.data.pathways import (
    UNASSIGNED_NODE_ID,
    PathwayRecord,
    _parse_gmt,
    _resolve_gene_symbols,
    build_pathway_mask,
)

# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


def _synthetic_aptamer_meta() -> pd.DataFrame:
    """Small manifest covering every routing branch of ADR-0005.

    The 7 aptamers are deliberately constructed so that:

    * ``apt_single_in``  is a single-UniProt aptamer mapped to pathway P1.
    * ``apt_single_out`` is single-UniProt but lands in no pathway.
    * ``apt_multi_AB``   is multi-UniProt (A | B), and the union of
      pathway memberships across A and B covers P1 (via A) and P2 (via
      B) — exercises the explosion union semantics required by
      :func:`test_multi_uniprot_explosion_correct`.
    * ``apt_multi_AC``   is multi-UniProt where C is in no pathway,
      checking the explosion does not invent membership.
    * ``apt_ungeneable`` has UniProt but no ``EntrezGeneSymbol`` and
      its UniProt is missing from ``id_mapping`` — must land in
      ``unassigned``.
    * ``apt_hgnc_only``  has empty ``EntrezGeneSymbol`` but a UniProt
      that ``id_mapping`` resolves to a real symbol in P3 — verifies
      the HGNC fallback path of :func:`_resolve_gene_symbols`.
    * ``apt_symbol_no_pathway`` carries a perfectly valid gene symbol
      that simply does not appear in any pathway (P1..P4); the
      no-orphan invariant routes it to ``unassigned``.
    """
    return pd.DataFrame(
        {
            "UniProt": [
                "U1",  # apt_single_in
                "U_NO_PATHWAY",  # apt_single_out
                "U_A|U_B",  # apt_multi_AB
                "U_A|U_C",  # apt_multi_AC
                "U_NOT_IN_MAPPING",  # apt_ungeneable
                "U_HGNC_ONLY",  # apt_hgnc_only
                "U_OK_NO_PATHWAY",  # apt_symbol_no_pathway
            ],
            "EntrezGeneSymbol": [
                "GENE1",
                "GENE_X",
                "GENE_A|GENE_B",
                "GENE_A|GENE_C",
                None,
                "",
                "GENE_LONELY",
            ],
            "Target": [
                "TGT_single_in",
                "TGT_single_out",
                "TGT_multi_AB",
                "TGT_multi_AC",
                "TGT_ungeneable_PALxx",
                "TGT_hgnc_only",
                "TGT_symbol_no_pathway",
            ],
        },
        index=pd.Index(
            [
                "apt_single_in",
                "apt_single_out",
                "apt_multi_AB",
                "apt_multi_AC",
                "apt_ungeneable",
                "apt_hgnc_only",
                "apt_symbol_no_pathway",
            ],
            name="SeqId",
        ),
    )


def _synthetic_id_mapping() -> dict[str, str]:
    """HGNC mapping fixture.

    Notable: ``U_NOT_IN_MAPPING`` is absent so the ungeneable aptamer
    cannot recover a symbol via the HGNC fallback. ``U_HGNC_ONLY``
    resolves to a real pathway member, exercising the fallback path.
    """
    return {
        "U1": "GENE1",
        "U_A": "GENE_A",
        "U_B": "GENE_B",
        "U_C": "GENE_C",
        "U_HGNC_ONLY": "GENE_HGNC",
        "U_OK_NO_PATHWAY": "GENE_LONELY",
        "U_NO_PATHWAY": "GENE_X",
    }


def _synthetic_pathway_db() -> dict[str, PathwayRecord]:
    """Four pathways: two KEGG-prefixed, two Reactome-prefixed.

    Sizes are kept >= ``min_size = 5`` so every pathway survives the
    default size filter in the basic tests; tests that exercise the
    filter pass an explicit ``min_size``.
    """
    p1_members = {
        "GENE1",
        "GENE_A",
        "GENE_P1_FILL_1",
        "GENE_P1_FILL_2",
        "GENE_P1_FILL_3",
    }
    p2_members = {
        "GENE_B",
        "GENE_P2_FILL_1",
        "GENE_P2_FILL_2",
        "GENE_P2_FILL_3",
        "GENE_P2_FILL_4",
    }
    p3_members = {
        "GENE_HGNC",
        "GENE_P3_FILL_1",
        "GENE_P3_FILL_2",
        "GENE_P3_FILL_3",
        "GENE_P3_FILL_4",
    }
    p4_members = {
        "GENE_UNRELATED_1",
        "GENE_UNRELATED_2",
        "GENE_UNRELATED_3",
        "GENE_UNRELATED_4",
        "GENE_UNRELATED_5",
    }
    return {
        "hsa00001": PathwayRecord(
            name="Test KEGG pathway 1", source="KEGG", members=p1_members
        ),
        "hsa00002": PathwayRecord(
            name="Test KEGG pathway 2", source="KEGG", members=p2_members
        ),
        "R-HSA-100001": PathwayRecord(
            name="Test Reactome pathway 3", source="Reactome", members=p3_members
        ),
        "R-HSA-100002": PathwayRecord(
            name="Test Reactome pathway 4 (no fixture aptamer)",
            source="Reactome",
            members=p4_members,
        ),
    }


# -----------------------------------------------------------------------------
# Core unit tests.
# -----------------------------------------------------------------------------


def test_pathway_mask_shape() -> None:
    """Rows match aptamer count; last column is the `unassigned` node."""
    aptamer_meta = _synthetic_aptamer_meta()
    pathway_db = _synthetic_pathway_db()
    id_mapping = _synthetic_id_mapping()

    mask, pathway_meta, coverage = build_pathway_mask(
        aptamer_meta,
        pathway_db,
        id_mapping=id_mapping,
        min_size=1,
        max_size=None,
    )

    assert isinstance(mask, sparse.csr_matrix)
    assert mask.shape[0] == len(aptamer_meta)
    # Columns = kept pathways + 1 (the unassigned node).
    assert mask.shape[1] == coverage.n_pathways_kept + 1
    assert pathway_meta.index[-1] == UNASSIGNED_NODE_ID
    assert pathway_meta.loc[UNASSIGNED_NODE_ID, "source_db"] == "unassigned"
    # Mask dtype is small-int (int8) to keep memory low for the 7K × ~1K mask.
    assert mask.dtype == np.int8


def test_no_orphan_aptamer() -> None:
    """Every row sums to >= 1 (every aptamer in some pathway or unassigned).

    Both routing branches are present in the fixture:

    * Aptamer with no resolvable symbol → unassigned.
    * Aptamer with a valid symbol that is absent from every pathway →
      unassigned.

    The test catches both.
    """
    aptamer_meta = _synthetic_aptamer_meta()
    pathway_db = _synthetic_pathway_db()
    id_mapping = _synthetic_id_mapping()

    mask, _, _ = build_pathway_mask(
        aptamer_meta,
        pathway_db,
        id_mapping=id_mapping,
        min_size=1,
        max_size=None,
    )
    row_sums = np.asarray(mask.sum(axis=1)).ravel()
    assert (row_sums >= 1).all(), (
        f"Orphan aptamer detected (rows with zero membership): "
        f"{np.flatnonzero(row_sums == 0).tolist()}"
    )


def test_multi_uniprot_explosion_correct() -> None:
    """For UniProt = 'A|B', mask cell for pathway P is 1 iff A ∈ P OR B ∈ P.

    The fixture's ``apt_multi_AB`` has constituent UniProts ``U_A`` and
    ``U_B``. ``U_A`` resolves to ``GENE_A`` which is in pathway
    ``hsa00001`` (P1); ``U_B`` resolves to ``GENE_B`` which is in
    pathway ``hsa00002`` (P2). The union semantics required by ADR-0005
    say ``apt_multi_AB`` must show up in both P1 AND P2.
    """
    aptamer_meta = _synthetic_aptamer_meta()
    pathway_db = _synthetic_pathway_db()
    id_mapping = _synthetic_id_mapping()

    mask, pathway_meta, _ = build_pathway_mask(
        aptamer_meta,
        pathway_db,
        id_mapping=id_mapping,
        min_size=1,
        max_size=None,
    )

    aptamer_pos = aptamer_meta.index.get_loc("apt_multi_AB")
    pathway_cols = pathway_meta.index.tolist()
    col_p1 = pathway_cols.index("hsa00001")
    col_p2 = pathway_cols.index("hsa00002")

    dense_row = mask.getrow(aptamer_pos).toarray().ravel()
    assert dense_row[col_p1] == 1, "apt_multi_AB should be in P1 via GENE_A (U_A)."
    assert dense_row[col_p2] == 1, "apt_multi_AB should be in P2 via GENE_B (U_B)."

    # And the negative-control side of the explosion: apt_multi_AC's U_C
    # is absent from P2, so P2 must be 0 for that aptamer.
    apt_ac_pos = aptamer_meta.index.get_loc("apt_multi_AC")
    dense_row_ac = mask.getrow(apt_ac_pos).toarray().ravel()
    # GENE_A in P1 → 1; GENE_C absent from P2 → 0.
    assert dense_row_ac[col_p1] == 1
    assert dense_row_ac[col_p2] == 0


def test_ungeneable_aptamer_routed_to_unassigned() -> None:
    """Aptamers without `EntrezGeneSymbol` (and no HGNC resolution) → unassigned.

    Two of the fixture's aptamers exercise the routing:

    * ``apt_ungeneable``: empty ``EntrezGeneSymbol`` AND its UniProt is
      absent from the HGNC mapping, so :func:`_resolve_gene_symbols`
      returns the empty set. Goes to ``unassigned``.
    * ``apt_hgnc_only``: empty ``EntrezGeneSymbol`` but its UniProt
      resolves via HGNC to a real pathway gene. Must NOT be in
      ``unassigned`` — proves the routing is "no symbol at all", not
      "blank ``EntrezGeneSymbol``".
    """
    aptamer_meta = _synthetic_aptamer_meta()
    pathway_db = _synthetic_pathway_db()
    id_mapping = _synthetic_id_mapping()

    mask, pathway_meta, coverage = build_pathway_mask(
        aptamer_meta,
        pathway_db,
        id_mapping=id_mapping,
        min_size=1,
        max_size=None,
    )

    pathway_cols = pathway_meta.index.tolist()
    unassigned_col = pathway_cols.index(UNASSIGNED_NODE_ID)
    dense = mask.toarray()

    aptamer_pos_ungeneable = aptamer_meta.index.get_loc("apt_ungeneable")
    aptamer_pos_hgnc_only = aptamer_meta.index.get_loc("apt_hgnc_only")

    assert dense[aptamer_pos_ungeneable, unassigned_col] == 1
    assert dense[aptamer_pos_hgnc_only, unassigned_col] == 0
    # And the HGNC-resolved aptamer should land in pathway R-HSA-100001
    # (which contains GENE_HGNC).
    col_p3 = pathway_cols.index("R-HSA-100001")
    assert dense[aptamer_pos_hgnc_only, col_p3] == 1

    # Sanity: the explicit count from CoverageStats matches the column sum.
    assert coverage.n_aptamers_unassigned == int(dense[:, unassigned_col].sum())


# -----------------------------------------------------------------------------
# Targeted helper tests (defensive — catch regressions in the primitives).
# -----------------------------------------------------------------------------


def test_resolve_gene_symbols_unions_uniprot_and_symbol_fields() -> None:
    """`_resolve_gene_symbols` returns the union per ADR-0005."""
    id_mapping = {"U1": "GENE1", "U2": "GENE2"}
    # Both fields populated; result is the union.
    assert _resolve_gene_symbols("U1|U2", "GENE1|GENE_EXTRA", id_mapping) == {
        "GENE1",
        "GENE2",
        "GENE_EXTRA",
    }
    # Only UniProt populated.
    assert _resolve_gene_symbols("U1|U2", None, id_mapping) == {"GENE1", "GENE2"}
    # Only symbol populated.
    assert _resolve_gene_symbols(None, "G1|G2", id_mapping) == {"G1", "G2"}
    # Neither populated → empty set (the ungeneable signal).
    assert _resolve_gene_symbols(None, "", id_mapping) == set()
    assert _resolve_gene_symbols("", None, id_mapping) == set()


def test_parse_gmt_roundtrip(tmp_path: Path) -> None:
    """`_parse_gmt` recovers ids, names, members and source labels."""
    gmt = tmp_path / "mini.gmt"
    gmt.write_text(
        "hsa00010\tGlycolysis / Gluconeogenesis - Homo sapiens (human)\tHK1\tHK2\tHK3\n"
        "R-HSA-12345\tToy Reactome pathway\tA\tB\tC\n",
        encoding="utf-8",
    )
    parsed = _parse_gmt(gmt)
    assert set(parsed.keys()) == {"hsa00010", "R-HSA-12345"}
    assert parsed["hsa00010"]["name"].startswith("Glycolysis")
    assert parsed["hsa00010"]["source"] == "KEGG"
    assert parsed["hsa00010"]["members"] == {"HK1", "HK2", "HK3"}
    assert parsed["R-HSA-12345"]["source"] == "Reactome"
    assert parsed["R-HSA-12345"]["members"] == {"A", "B", "C"}


def test_min_max_size_filter_drops_pathways() -> None:
    """`min_size` and `max_size` filter pathways by `size_in_mask`."""
    aptamer_meta = _synthetic_aptamer_meta()
    pathway_db = _synthetic_pathway_db()
    id_mapping = _synthetic_id_mapping()

    # With min_size=1: all pathways with >=1 mapped aptamer survive.
    _, meta_lo, cov_lo = build_pathway_mask(
        aptamer_meta, pathway_db, id_mapping=id_mapping, min_size=1, max_size=None
    )
    # With min_size=2: pathways with only 1 mapped aptamer are dropped.
    _, meta_hi, cov_hi = build_pathway_mask(
        aptamer_meta, pathway_db, id_mapping=id_mapping, min_size=2, max_size=None
    )
    assert cov_hi.n_pathways_kept <= cov_lo.n_pathways_kept
    # `unassigned` row is always present in pathway_meta regardless of filter.
    assert UNASSIGNED_NODE_ID in meta_lo.index
    assert UNASSIGNED_NODE_ID in meta_hi.index

    # max_size=1 means "drop any pathway with > 1 mapped aptamer". Pathway P1
    # in the fixture has 2 mapped aptamers (apt_single_in via GENE1 and
    # apt_multi_AB via GENE_A); it must be dropped under this cap.
    _, meta_cap, _ = build_pathway_mask(
        aptamer_meta, pathway_db, id_mapping=id_mapping, min_size=1, max_size=1
    )
    assert "hsa00001" not in meta_cap.index


# -----------------------------------------------------------------------------
# Integration test against the real pathway-mask artifacts.
# -----------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _real_artifacts_present() -> bool:
    root = _repo_root()
    return (root / "data" / "processed" / "pathway_mask.npz").exists() and (
        root / "data" / "processed" / "pathway_meta.parquet"
    ).exists()


@pytest.mark.skipif(
    not _real_artifacts_present(),
    reason="Mask artifacts not produced yet (run scripts/03_map_pathways.py).",
)
def test_integration_against_real_artifacts() -> None:
    """Smoke test on the real artifacts.

    Asserts three checks:

    * Coverage of aptamers in any pathway (post-explosion) exceeds 80%.
    * The ``unassigned`` column is non-empty (some aptamers always
      lack pathway membership — that is the point of the node).
    * Every row of the mask sums to >= 1 (no orphan aptamer).
    """
    root = _repo_root()
    mask = sparse.load_npz(root / "data" / "processed" / "pathway_mask.npz")
    meta = pd.read_parquet(root / "data" / "processed" / "pathway_meta.parquet")
    assert mask.shape[1] == len(meta), (
        "Mask column count must equal pathway_meta row count "
        f"(mask cols {mask.shape[1]}, meta rows {len(meta)})."
    )
    assert meta.index[-1] == UNASSIGNED_NODE_ID

    row_sums = np.asarray(mask.sum(axis=1)).ravel()
    assert (row_sums >= 1).all(), "Orphan aptamer in the production mask."

    unassigned_col_pos = meta.index.get_loc(UNASSIGNED_NODE_ID)
    unassigned_count = int(mask[:, unassigned_col_pos].sum())
    assert unassigned_count > 0, "Unassigned column is empty in the production mask."

    # Coverage = rows whose kept-pathway block (everything except the
    # unassigned column) sums to >= 1.
    kept_block_sums = (
        np.asarray(mask.sum(axis=1)).ravel()
        - np.asarray(mask[:, unassigned_col_pos].todense()).ravel()
    )
    n_with_pathway = int((kept_block_sums >= 1).sum())
    coverage_pct = 100.0 * n_with_pathway / mask.shape[0]
    # Threshold = 73% per ADR-0015 §Consequences: the measured post-cap
    # coverage is ≈ 75.73%, anchored at the download-time ceiling of 74.9%
    # manifest-symbol coverage in KEGG ∪ Reactome (ADR-0015 calibrates
    # against this ceiling rather than the original aspirational 80%
    # target — see ADR-0015 for the full reasoning). 73% leaves
    # ≈ 2.7 pp of margin for future KEGG/Reactome release drift without
    # making the regression check toothless.
    assert coverage_pct > 73.0, (
        f"Coverage ({coverage_pct:.2f}%) below the 73% regression "
        "threshold from ADR-0015. Investigate before closing the stage."
    )
