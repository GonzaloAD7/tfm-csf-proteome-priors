"""Reliable-aptamer list of a preregistered sensitivity (metadata only, pre-G0).

Reads the composition config ``configs/aptamer_reliability.yaml`` and, with
:mod:`tfm.data.aptamer_reliability`:

1. opens the supplementary archive of Puerta et al. (2025) downloaded from
   Europe PMC, checking the sha256 of the archive, of the article's own
   ``ijms-26-00286-s001.zip`` inside it and of the workbook inside that (all
   read in memory; nothing is extracted);
2. reads Supplementary Table 1 (one row per aptamer and Olink analyte) and
   keeps the aptamers with intra-platform Spearman rho >= 0.5 between the
   two SomaScan experiments (the paper's GOOD category, scores 1-3 and A);
3. restricts them to this study's 7,005 aptamers (``aptamer_meta.parquet``),
   in the column order of ``somascan_log2.parquet``;
4. describes, for the record, what the restriction does to the expert mask
   (the sensitivity analysis builds the restricted mask and its
   permutations; ADR-0025);
5. writes ``data/processed/aptamer_reliability/reliable_seqids.txt`` (one
   SeqId per line) and ``reports/logs/aptamer_reliability.txt``.

The sha256 of the list is the preregistered fingerprint. No patient value
and no outcome is read;
the log holds counts only.
"""

from __future__ import annotations

import hashlib
import io
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import scipy.sparse as sp
from omegaconf import DictConfig

from tfm.data.aptamer_reliability import (
    match_panel,
    read_xlsx_sheet,
    reliability_table,
    reliable_seqids,
    restricted_mask_summary,
    seqid_list_bytes,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _checked(data: bytes, expected: str, what: str) -> bytes:
    found = _sha256(data)
    if found != str(expected):
        raise ValueError(f"sha256 of {what} is {found}, pinned {expected}.")
    return data


def read_workbook(src: DictConfig) -> bytes:
    """Workbook bytes from the downloaded archive, every layer sha256-checked."""
    archive_path = Path(src.dir) / str(src.archive)
    archive = _checked(archive_path.read_bytes(), src.archive_sha256, str(src.archive))
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        member = _checked(
            outer.read(str(src.member)), src.member_sha256, str(src.member)
        )
    with zipfile.ZipFile(io.BytesIO(member)) as inner:
        return _checked(
            inner.read(str(src.workbook)), src.workbook_sha256, str(src.workbook)
        )


def _match(found: int, expected: int) -> str:
    return "MATCH" if found == expected else "DIFF"


def run(cfg: DictConfig) -> dict[str, Any]:
    """Build the list and the log; return the counts (for tests and the caller)."""
    rel_cfg = cfg.aptamer_reliability
    src = rel_cfg.source
    workbook = read_workbook(src)
    rows = read_xlsx_sheet(io.BytesIO(workbook), str(src.sheet))
    table = reliability_table(rows)
    reliable, audit = reliable_seqids(table, min_rho=float(rel_cfg.min_rho))

    panel = pd.read_parquet(cfg.data.outputs.aptamer_meta_parquet).index.astype(str)
    kept, panel_audit = match_panel(list(panel), table["seq_id"], reliable)

    mask_path = Path(rel_cfg.expert_mask_npz)
    _checked(mask_path.read_bytes(), rel_cfg.expert_mask_sha256, mask_path.name)
    mask = sp.load_npz(mask_path)
    if mask.shape[0] != len(panel):
        raise ValueError(f"Mask rows {mask.shape[0]} != panel size {len(panel)}.")
    keep_rows = np.isin(np.asarray(panel), np.asarray(kept))
    summary = restricted_mask_summary(mask, keep_rows, int(rel_cfg.min_node_size))

    payload = seqid_list_bytes(kept)
    list_sha = _sha256(payload)
    out_list = Path(rel_cfg.output_list)
    ensure_dir(out_list.parent)
    out_list.write_bytes(payload)

    expected = rel_cfg.expected
    pa = panel_audit
    s = summary
    lines = [
        "Reliable aptamers in CSF (Puerta et al. 2025) — preregistered sensitivity 3",
        "=" * 76,
        f"Run (UTC)          : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD)     : {_resolve_git_sha()}",
        f"Source             : {' '.join(str(src.citation).split())}",
        f"Downloaded         : {src.downloaded} from {src.url}",
        f"Archive            : {src.archive} (sha256 {src.archive_sha256})",
        f"  article archive  : {src.member} (sha256 {src.member_sha256})",
        f"  workbook         : {src.workbook} (sha256 {src.workbook_sha256})",
        f"  sheet            : {src.sheet}",
        "Metadata only: no patient value and no outcome read; the supplement's",
        "association columns are not used.",
        "",
        f"Criterion: intra-platform Spearman rho >= {rel_cfg.min_rho}",
        "between SomaScanA and SomaScanB (the paper's GOOD category, scores 1-3, A).",
        "",
        "Source table",
        "------------",
        f"Rows (aptamer x Olink analyte) : {audit['n_rows']}",
        f"Unique SeqIds                  : {audit['n_seqids']}",
        f"Rows with rho missing          : {audit['n_rho_missing']}",
        f"Reliable rows                  : {audit['n_rows_reliable']} "
        f"(paper {expected.n_rows_reliable_source}) "
        f"{_match(audit['n_rows_reliable'], int(expected.n_rows_reliable_source))}",
        f"Reliable aptamers (unique)     : {audit['n_reliable']} "
        f"(paper {expected.n_reliable_source}) "
        f"{_match(audit['n_reliable'], int(expected.n_reliable_source))}",
        f"Rows whose GOOD label disagrees with the threshold : "
        f"{audit['n_category_mismatch']}",
        f"Rows whose score (1-3, A) disagrees with it        : "
        f"{audit['n_score_mismatch']}",
        "",
        "This study's panel (aptamer_meta.parquet)",
        "-----------------------------------------",
        f"Aptamers in the panel              : {pa['n_panel']}",
        f"  present in the source table      : {pa['n_panel_in_source']}",
        f"  absent (counted as not reliable) : {pa['n_panel_absent_from_source']}",
        f"Reliable aptamers in the panel     : {pa['n_reliable_in_panel']}",
        f"Reliable aptamers not in the panel : {pa['n_reliable_not_in_panel']}",
        f"List written                       : {out_list.name} "
        f"({len(kept)} SeqIds, one per line, panel order)",
        f"List sha256                        : {list_sha}",
        "",
        "Expert mask restricted to the reliable aptamers (descriptive; nodes with",
        f">= {rel_cfg.min_node_size} reliable proteins kept)",
        "-" * 76,
        f"Reliable proteins with a pathway (mask rows)  : {int(s['n_kept_assigned'])}",
        "Reliable proteins of the dense block          : "
        f"{int(s['n_kept_unassigned'])}",
        f"Nodes kept                                    : {int(s['n_nodes_kept'])} "
        f"of {int(s['n_nodes'])}",
        f"Kept node size (median, min, max)             : "
        f"{s['median_kept_node_size']:g}, {int(s['min_kept_node_size'])}, "
        f"{int(s['max_kept_node_size'])}",
        "Connections kept                              : "
        f"{int(s['n_connections_kept'])}",
        f"Reliable proteins with a pathway left without : "
        f"{int(s['n_assigned_left_without_node'])}",
        "  a node (all their nodes dropped)",
    ]
    log_path = Path(rel_cfg.log)
    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(
        "Reliable aptamers: %d in the source, %d in the panel; list sha256 %s",
        audit["n_reliable"],
        panel_audit["n_reliable_in_panel"],
        list_sha,
    )
    return {**audit, **panel_audit, **summary, "list_sha256": list_sha}


@hydra.main(
    version_base=None, config_path="../configs", config_name="aptamer_reliability"
)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run(cfg)


if __name__ == "__main__":
    main()
