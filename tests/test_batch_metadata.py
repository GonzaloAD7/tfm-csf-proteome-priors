"""Tests of plate / batch metadata discovery (real-data integration).

The batch-metadata loader reads the leading non-aptamer columns of the
Cruchaga lab post-QC matrix CSV and restricts them to the main
cohort baseline. Re-creating that delivery under a synthetic fixture
would invent invariants the loader does not own; we therefore run these
tests directly against the real ADNI delivery and ``pytest.skip`` when
``ADNI_DATA_DIR``, the SomaScan matrix, the cohort parquet,
or the covariates parquet is unavailable.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from tfm.data.preprocessing import load_batch_metadata

_MATRIX_FILENAME = "CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv"


def _adni_dir() -> Path | None:
    raw = os.environ.get("ADNI_DATA_DIR")
    if not raw:
        return None
    path = Path(raw)
    return path if path.exists() else None


def _interim_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "interim"


def _cohort_parquet_path() -> Path:
    return _interim_dir() / "cohort.parquet"


def _covariates_parquet_path() -> Path:
    return _interim_dir() / "covariates_baseline.parquet"


def _required_files_present() -> bool:
    adni = _adni_dir()
    if adni is None:
        return False
    matrix = adni / _MATRIX_FILENAME
    return (
        matrix.exists()
        and _cohort_parquet_path().exists()
        and _covariates_parquet_path().exists()
    )


pytestmark = pytest.mark.skipif(
    not _required_files_present(),
    reason=(
        "ADNI_DATA_DIR, SomaScan matrix, data/interim/cohort.parquet, "
        "or data/interim/covariates_baseline.parquet missing"
    ),
)


def _cfg() -> OmegaConf:
    adni = _adni_dir()
    assert adni is not None  # pytestmark guards execution
    return OmegaConf.create(
        {
            "files": {
                "somascan_matrix": str(adni / _MATRIX_FILENAME),
            },
            "outputs": {
                "cohort_parquet": str(_cohort_parquet_path()),
            },
            "cohort": {
                "baseline_visit_code": "bl",
                "somascan_visit_col": "VISCODE2",
            },
        }
    )


@pytest.fixture(scope="module")
def batch() -> pd.DataFrame:
    return load_batch_metadata(_cfg())


@pytest.fixture(scope="module")
def cohort_rids() -> set[int]:
    cohort = pd.read_parquet(_cohort_parquet_path())
    return set(cohort["RID"].astype(int).tolist())


def test_batch_metadata_indexed_by_cohort_rids(
    batch: pd.DataFrame, cohort_rids: set[int]
) -> None:
    """RID index of `batch_metadata.parquet` equals the cohort RID set."""
    assert batch.index.name == "RID"
    batch_rids = set(int(r) for r in batch.index.tolist())
    assert batch_rids == cohort_rids


def test_plate_id_no_nan(batch: pd.DataFrame) -> None:
    """Every cohort RID has a non-null plate_id."""
    assert "plate_id" in batch.columns
    assert int(batch["plate_id"].isna().sum()) == 0
    # Defensive: also reject blank / 'nan' strings disguised as values.
    as_str = batch["plate_id"].astype("string").str.strip()
    assert int((as_str == "").sum()) == 0
    assert int((as_str.str.lower() == "nan").sum()) == 0


def test_all_four_strata_present(batch: pd.DataFrame) -> None:
    """Cohort-level marginal covers every cell of ADR-0006's 4-cell stratum.

    The semantics here is cohort-level coverage of the four
    ``event × APOE4_carrier`` strata after joining plate metadata
    with `cohort.event` and `covariates_baseline.apoe4`; per-plate
    coverage is NOT required (and would not be feasible at N=339
    across 36 plates).
    """
    cohort = pd.read_parquet(_cohort_parquet_path())
    covariates = pd.read_parquet(_covariates_parquet_path())

    cohort_idx = cohort.set_index(cohort["RID"].astype(int))
    cov_idx = covariates.set_index(covariates["RID"].astype(int))

    joined = batch.copy()
    joined["event"] = cohort_idx.loc[joined.index, "event"].astype(int)
    joined["APOE4_carrier"] = (
        cov_idx.loc[joined.index, "apoe4"].astype(int) > 0
    ).astype(int)

    strata = joined.groupby(["event", "APOE4_carrier"]).size()
    expected_cells = {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert set(strata.index.tolist()) == expected_cells
    assert int(strata.min()) > 0


def test_no_extra_subjects_in_batch_metadata(
    batch: pd.DataFrame, cohort_rids: set[int]
) -> None:
    """No RID in batch metadata is outside the main cohort."""
    batch_rids = set(int(r) for r in batch.index.tolist())
    extras = batch_rids - cohort_rids
    assert extras == set(), (
        f"batch_metadata.parquet contains {len(extras)} RID(s) absent "
        f"from cohort.parquet: {sorted(extras)[:10]}"
    )
