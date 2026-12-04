"""Cohort-builder tests.

Synthetic-fixture unit tests cover the cohort logic deterministically. An
optional integration-style test loads the real ADNIMERGE/Cruchaga delivery and
checks the ADR-0009 expected counts (N=339, events=170, censored=169); it is
skipped when ``ADNI_DATA_DIR`` is unset or its files are missing.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from tfm.data.adni import build_cohort, build_cohort_from_tables


def _make_cfg(min_censored_days: int = 730) -> OmegaConf:
    return OmegaConf.create(
        {
            "cohort": {
                "baseline_dx_allowed": ["EMCI", "LMCI"],
                "min_censored_followup_days": min_censored_days,
                "baseline_visit_code": "bl",
                "adnimerge_visit_col": "VISCODE",
                "somascan_visit_col": "VISCODE2",
            },
        }
    )


def _row(rid: int, viscode: str, examdate: str, dx_bl: str, dx: str | None) -> dict:
    return {
        "RID": rid,
        "VISCODE": viscode,
        "EXAMDATE": examdate,
        "DX_bl": dx_bl,
        "DX": dx,
    }


def _build_synthetic_cohort() -> pd.DataFrame:
    """Construct a controlled cohort exercising every code path."""
    rows: list[dict] = []

    # RID 1: pure converter, EMCI, MCI -> Dementia at 400 days. Should be kept.
    rows += [
        _row(1, "bl", "2020-01-01", "EMCI", "MCI"),
        _row(1, "m12", "2020-12-15", "EMCI", "MCI"),
        _row(1, "m24", "2021-02-05", "EMCI", "Dementia"),
        _row(1, "m36", "2022-01-10", "EMCI", "Dementia"),
    ]

    # RID 2: censored long, LMCI, never converts. 1100 days follow-up. Kept.
    rows += [
        _row(2, "bl", "2020-01-01", "LMCI", "MCI"),
        _row(2, "m12", "2021-01-05", "LMCI", "MCI"),
        _row(2, "m24", "2022-01-05", "LMCI", "MCI"),
        _row(2, "m36", "2023-01-05", "LMCI", "MCI"),
    ]

    # RID 3: censored short (200 days), LMCI. Dropped by filter B.
    rows += [
        _row(3, "bl", "2020-01-01", "LMCI", "MCI"),
        _row(3, "m06", "2020-07-19", "LMCI", "MCI"),
    ]

    # RID 4: reverter who later converts. EMCI -> CN -> MCI -> Dementia at 730d.
    rows += [
        _row(4, "bl", "2020-01-01", "EMCI", "MCI"),
        _row(4, "m12", "2020-12-15", "EMCI", "CN"),
        _row(4, "m24", "2021-12-15", "EMCI", "MCI"),
        _row(4, "m30", "2022-01-01", "EMCI", "Dementia"),
    ]

    # RID 5: reverter who never converts; long follow-up. LMCI.
    rows += [
        _row(5, "bl", "2020-01-01", "LMCI", "MCI"),
        _row(5, "m12", "2021-01-05", "LMCI", "CN"),
        _row(5, "m36", "2023-01-10", "LMCI", "CN"),
    ]

    # RID 6: AD at baseline -> ineligible.
    rows += [
        _row(6, "bl", "2020-01-01", "AD", "Dementia"),
        _row(6, "m12", "2021-01-05", "AD", "Dementia"),
    ]

    # RID 7: CN at baseline -> ineligible.
    rows += [
        _row(7, "bl", "2020-01-01", "CN", "CN"),
    ]

    # RID 8: EMCI baseline but no SomaScan sample at baseline -> excluded.
    rows += [
        _row(8, "bl", "2020-01-01", "EMCI", "MCI"),
        _row(8, "m12", "2021-01-10", "EMCI", "MCI"),
        _row(8, "m24", "2022-01-15", "EMCI", "MCI"),
        _row(8, "m36", "2023-01-20", "EMCI", "MCI"),
    ]

    # RID 9: EMCI baseline, only baseline visit (no post-baseline DX). Dropped.
    rows += [
        _row(9, "bl", "2020-01-01", "EMCI", "MCI"),
    ]

    # RID 10: EMCI converter with very short follow-up (180 days). Kept.
    rows += [
        _row(10, "bl", "2020-01-01", "EMCI", "MCI"),
        _row(10, "m06", "2020-06-30", "EMCI", "Dementia"),
    ]

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_cohort() -> pd.DataFrame:
    cfg = _make_cfg()
    adnimerge = _build_synthetic_cohort()
    # All eligible RIDs except RID 8 have a baseline SomaScan sample.
    somascan_rids = {1, 2, 3, 4, 5, 6, 7, 9, 10}
    return build_cohort_from_tables(adnimerge, somascan_rids, cfg)


def test_no_duplicates_by_rid(synthetic_cohort: pd.DataFrame) -> None:
    assert synthetic_cohort["RID"].is_unique


def test_event_in_zero_one(synthetic_cohort: pd.DataFrame) -> None:
    assert set(synthetic_cohort["event"].unique()).issubset({0, 1})


def test_time_positive_for_all(synthetic_cohort: pd.DataFrame) -> None:
    # Filter B + the no-post-baseline-DX rule guarantee strictly positive times
    # in the final cohort.
    assert (synthetic_cohort["time_to_event_days"] > 0).all()


def test_censored_have_at_least_24mo(synthetic_cohort: pd.DataFrame) -> None:
    censored = synthetic_cohort[synthetic_cohort["event"] == 0]
    assert (censored["time_to_event_days"] >= 730).all()


def test_baseline_dx_is_emci_or_lmci(synthetic_cohort: pd.DataFrame) -> None:
    assert set(synthetic_cohort["baseline_dx"].unique()).issubset({"EMCI", "LMCI"})


def test_all_subjects_have_somascan(synthetic_cohort: pd.DataFrame) -> None:
    assert synthetic_cohort["has_somascan"].all()
    # Every retained RID was in the supplied somascan baseline set.
    expected = {1, 2, 4, 5, 10}
    assert set(synthetic_cohort["RID"].tolist()) == expected


def test_reverter_who_converts_is_event_one(synthetic_cohort: pd.DataFrame) -> None:
    row = synthetic_cohort.set_index("RID").loc[4]
    assert bool(row["had_reversion"]) is True
    assert int(row["event"]) == 1
    # 2020-01-01 → 2022-01-01 spans the 2020 leap year, hence 731 days.
    assert int(row["time_to_event_days"]) == 731


def test_reverter_who_never_converts_is_event_zero(
    synthetic_cohort: pd.DataFrame,
) -> None:
    row = synthetic_cohort.set_index("RID").loc[5]
    assert bool(row["had_reversion"]) is True
    assert int(row["event"]) == 0


def test_short_follow_up_converter_is_kept(synthetic_cohort: pd.DataFrame) -> None:
    row = synthetic_cohort.set_index("RID").loc[10]
    assert int(row["event"]) == 1
    assert int(row["time_to_event_days"]) == 181  # 2020-06-30 minus 2020-01-01


def test_no_post_baseline_dx_subject_dropped(synthetic_cohort: pd.DataFrame) -> None:
    assert 9 not in synthetic_cohort["RID"].tolist()


def test_subject_without_baseline_somascan_excluded(
    synthetic_cohort: pd.DataFrame,
) -> None:
    assert 8 not in synthetic_cohort["RID"].tolist()


def test_columns_match_required_schema(synthetic_cohort: pd.DataFrame) -> None:
    expected = [
        "RID",
        "baseline_date",
        "baseline_dx",
        "has_somascan",
        "last_visit_date",
        "event",
        "time_to_event_days",
        "n_followup_visits",
        "had_reversion",
        "last_dx_observed",
    ]
    assert list(synthetic_cohort.columns) == expected


# -----------------------------------------------------------------------------
# Integration-style check against the real ADNIMERGE delivery (skipped when
# the data files are not available).
# -----------------------------------------------------------------------------


def _adni_dir() -> Path | None:
    raw = os.environ.get("ADNI_DATA_DIR")
    if not raw:
        return None
    path = Path(raw)
    return path if path.exists() else None


@pytest.mark.skipif(
    _adni_dir() is None, reason="ADNI_DATA_DIR not configured or missing"
)
def test_real_cohort_matches_adr0009_expectation() -> None:
    """Real ADNIMERGE delivery yields the ADR-0009 canonical counts.

    ADR-0009 supersedes ADR-0007's N=338 count: with filter B specified
    as ``time_to_event_days >= 730``, the cohort lands at N=339
    (170 converters, 169 censored) — one censored subject sits exactly on the
    730-day boundary and is therefore included.
    """
    adni_dir = _adni_dir()
    assert adni_dir is not None  # for type-checkers
    adnimerge_csv = adni_dir / "ADNIMERGE_27Apr2026.csv"
    somascan_csv = (
        adni_dir / "CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv"
    )
    if not adnimerge_csv.exists() or not somascan_csv.exists():
        pytest.skip("ADNI raw files not present")

    cfg = OmegaConf.create(
        {
            "files": {
                "adnimerge": str(adnimerge_csv),
                "somascan_matrix": str(somascan_csv),
            },
            "cohort": {
                "baseline_dx_allowed": ["EMCI", "LMCI"],
                "min_censored_followup_days": 730,
                "baseline_visit_code": "bl",
                "adnimerge_visit_col": "VISCODE",
                "somascan_visit_col": "VISCODE2",
            },
        }
    )
    cohort = build_cohort(cfg)

    n = len(cohort)
    events = int(cohort["event"].sum())
    censored = n - events
    # ADR-0009 expectation, with a ±2 tolerance.
    assert abs(n - 339) <= 2, f"N={n} (expected 339 ± 2)"
    assert abs(events - 170) <= 2, f"events={events} (expected 170 ± 2)"
    assert abs(censored - 169) <= 2, f"censored={censored} (expected 169 ± 2)"
