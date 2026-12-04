"""Covariate-extraction tests (Aβ42 recoding of ADR-0018 included).

Synthetic-fixture unit tests cover the extraction logic, the Elecsys parser
audit, and every "abort loudly" path. The project parses Aβ42 ">X" strings
with ``upper_saturation="clip"`` (ADR-0018); the ADR-0010 tests that expect
NaN for ">1700" are kept and run with ``upper_saturation="nan"``.
Integration-style tests load the real ADNIMERGE delivery and the cohort
parquet to verify the 339-row contract (ADR-0009, superseding
ADR-0007's N=338), and the written covariate tables to verify the Aβ42
clipping; they are skipped when the real data is not available and assert
counts only.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from tfm.data.adni import (
    ABETA42_SATURATED_HIGH_COLUMN,
    elecsys_upper_saturated,
    extract_baseline_covariates,
    extract_covariates_from_tables,
    make_missingness_report,
    parse_elecsys_column,
)

_EXPECTED_COLUMNS: list[str] = [
    "RID",
    "age",
    "sex",
    "education",
    "apoe4",
    "mmse",
    "cdrsb",
    "adas13",
    "faq",
    "ravlt_immediate",
    "abeta42",
    "ttau",
    "ptau181",
    "abeta42_saturated_high",
]


def _cfg(abeta42_upper_saturation: str | None = "clip") -> OmegaConf:
    """Minimal data config; ``None`` leaves the Aβ42 key out."""
    cfg: dict[str, object] = {
        "cohort": {
            "baseline_visit_code": "bl",
            "adnimerge_visit_col": "VISCODE",
        },
    }
    if abeta42_upper_saturation is not None:
        cfg["covariates"] = {"abeta42_upper_saturation": abeta42_upper_saturation}
    return OmegaConf.create(cfg)


def _adnimerge_baseline_row(
    rid: int,
    *,
    viscode: str = "bl",
    age: float = 72.0,
    ptgender: str = "Male",
    ptedu: int = 16,
    apoe4: int = 0,
    mmse: float = 28.0,
    cdrsb: float = 1.5,
    adas13: float = 12.0,
    faq: float = 2.0,
    ravlt_immediate: float = 35.0,
    abeta: object = 1100.0,
    tau: object = 250.0,
    ptau: object = 22.0,
) -> dict[str, object]:
    return {
        "RID": rid,
        "VISCODE": viscode,
        "AGE": age,
        "PTGENDER": ptgender,
        "PTEDUCAT": ptedu,
        "APOE4": apoe4,
        "MMSE": mmse,
        "CDRSB": cdrsb,
        "ADAS13": adas13,
        "FAQ": faq,
        "RAVLT_immediate": ravlt_immediate,
        "ABETA": abeta,
        "TAU": tau,
        "PTAU": ptau,
    }


def _build_synthetic_adnimerge() -> pd.DataFrame:
    """Construct a controlled ADNIMERGE-like table for the synthetic cohort."""
    rows: list[dict[str, object]] = []

    # RID 1: vanilla converter, female, APOE4=1.
    rows.append(
        _adnimerge_baseline_row(
            1,
            age=68.5,
            ptgender="Female",
            ptedu=14,
            apoe4=1,
            mmse=27.0,
            cdrsb=2.0,
            adas13=15.0,
            faq=3.0,
            ravlt_immediate=30.0,
            abeta=900.0,
            tau=320.0,
            ptau=28.0,
        )
    )
    # Non-baseline visit for RID 1 (must be ignored).
    rows.append(
        _adnimerge_baseline_row(
            1,
            viscode="m12",
            age=69.5,
            ptgender="Female",
            mmse=26.0,
        )
    )

    # RID 2: ABETA assay-limit lower bound (string "<8.0").
    rows.append(
        _adnimerge_baseline_row(
            2,
            age=75.0,
            ptgender="Male",
            apoe4=0,
            abeta="<8.0",
            tau=210.0,
            ptau=18.0,
        )
    )

    # RID 3: ABETA assay-limit upper bound (string ">1700.0").
    rows.append(
        _adnimerge_baseline_row(
            3,
            age=70.0,
            ptgender="Male",
            apoe4=2,
            abeta=">1700.0",
            tau=180.0,
            ptau=15.0,
        )
    )

    # RID 4: all CSF NaN, ADAS13 NaN — must be preserved as NaN, not dropped.
    rows.append(
        _adnimerge_baseline_row(
            4,
            age=80.0,
            ptgender="Female",
            apoe4=1,
            adas13=np.nan,
            abeta=np.nan,
            tau=np.nan,
            ptau=np.nan,
        )
    )

    return pd.DataFrame(rows)


def _build_synthetic_cohort() -> pd.DataFrame:
    """Cohort dataframe matching `_build_synthetic_adnimerge`."""
    return pd.DataFrame(
        {
            "RID": [1, 2, 3, 4],
            "event": [1, 1, 0, 0],
        }
    )


@pytest.fixture
def synthetic_adnimerge() -> pd.DataFrame:
    return _build_synthetic_adnimerge()


@pytest.fixture
def synthetic_cohort() -> pd.DataFrame:
    return _build_synthetic_cohort()


@pytest.fixture
def synthetic_covariates(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> pd.DataFrame:
    """Covariates with the project setting (ADR-0018: Aβ42 '>X' clipped)."""
    return extract_covariates_from_tables(synthetic_adnimerge, synthetic_cohort, _cfg())


@pytest.fixture
def synthetic_covariates_adr0010(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> pd.DataFrame:
    """Covariates parsed with ADR-0010 (Aβ42 '>X' -> NaN)."""
    return extract_covariates_from_tables(
        synthetic_adnimerge, synthetic_cohort, _cfg("nan")
    )


# -----------------------------------------------------------------------------
# Mandatory unit tests (synthetic).
# -----------------------------------------------------------------------------


def test_one_row_per_cohort_rid(
    synthetic_covariates: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    cohort_rids = set(synthetic_cohort["RID"].tolist())
    assert set(synthetic_covariates["RID"].tolist()) == cohort_rids
    assert len(synthetic_covariates) == len(cohort_rids)


def test_no_duplicates_by_rid(synthetic_covariates: pd.DataFrame) -> None:
    assert synthetic_covariates["RID"].is_unique


def test_age_range(synthetic_covariates: pd.DataFrame) -> None:
    ages = synthetic_covariates["age"].dropna()
    assert (ages >= 50).all()
    assert (ages <= 95).all()


def test_mmse_range(synthetic_covariates: pd.DataFrame) -> None:
    mmse = synthetic_covariates["mmse"].dropna()
    assert (mmse >= 0).all()
    assert (mmse <= 30).all()


def test_cdrsb_range(synthetic_covariates: pd.DataFrame) -> None:
    cdrsb = synthetic_covariates["cdrsb"].dropna()
    assert (cdrsb >= 0).all()
    assert (cdrsb <= 18).all()


def test_education_range(synthetic_covariates: pd.DataFrame) -> None:
    edu = synthetic_covariates["education"].dropna()
    assert (edu >= 0).all()
    assert (edu <= 25).all()


def test_apoe4_in_zero_one_two(synthetic_covariates: pd.DataFrame) -> None:
    apoe4 = synthetic_covariates["apoe4"].dropna()
    assert set(apoe4.tolist()).issubset({0, 1, 2})


def test_sex_categorical(synthetic_covariates: pd.DataFrame) -> None:
    sex = synthetic_covariates["sex"]
    assert isinstance(sex.dtype, pd.CategoricalDtype)
    assert set(sex.dropna().tolist()).issubset({"M", "F"})


def test_csf_columns_numeric(
    synthetic_covariates: pd.DataFrame, synthetic_covariates_adr0010: pd.DataFrame
) -> None:
    for table in (synthetic_covariates, synthetic_covariates_adr0010):
        for col in ("abeta42", "ttau", "ptau181"):
            assert pd.api.types.is_float_dtype(table[col]), col
    # ADR-0010: saturated assay strings ('<X', '>X') are recoded to NaN; the
    # remainder of the column stays float, so dtype is preserved.
    abeta = synthetic_covariates_adr0010.set_index("RID")["abeta42"]
    assert pd.isna(abeta.loc[2])
    assert pd.isna(abeta.loc[3])


def test_no_imputation_applied(synthetic_covariates: pd.DataFrame) -> None:
    # RID 4 has ADAS13/ABETA/TAU/PTAU NaN in the input; they must survive.
    assert synthetic_covariates.isna().any().any()
    row4 = synthetic_covariates.set_index("RID").loc[4]
    assert pd.isna(row4["abeta42"])
    assert pd.isna(row4["ttau"])
    assert pd.isna(row4["ptau181"])
    assert pd.isna(row4["adas13"])


def test_event_not_in_covariates(synthetic_covariates: pd.DataFrame) -> None:
    assert "event" not in synthetic_covariates.columns


def test_missing_required_column_raises(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    truncated = synthetic_adnimerge.drop(columns=["FAQ"])
    with pytest.raises(ValueError, match="FAQ"):
        extract_covariates_from_tables(truncated, synthetic_cohort, _cfg())


# -----------------------------------------------------------------------------
# Elecsys parser audit.
# -----------------------------------------------------------------------------


def test_parse_elecsys_strips_lower_and_upper_bounds() -> None:
    series = pd.Series(["<8.0", ">1700.0", "1234.5", np.nan, ""])
    parsed, audit = parse_elecsys_column(series, upper_saturation="nan")
    # ADR-0010: saturated values map to NaN; clean numerics still coerce.
    assert pd.isna(parsed.iloc[0])
    assert pd.isna(parsed.iloc[1])
    assert parsed.iloc[2] == pytest.approx(1234.5)
    assert pd.isna(parsed.iloc[3])
    assert pd.isna(parsed.iloc[4])
    assert audit["n_lower_stripped"] == 1
    assert audit["n_upper_stripped"] == 1
    assert audit["n_upper_clipped"] == 0
    assert audit["n_input_nan"] == 2  # NaN + empty string both count as input-NaN
    assert audit["n_total"] == 5


def test_parse_elecsys_default_mode_is_adr0010() -> None:
    """Without ``upper_saturation`` the parser keeps ADR-0010 (tau, pTau181)."""
    parsed, audit = parse_elecsys_column(pd.Series([">1700", "<80"]))
    assert parsed.isna().all()
    assert audit["n_upper_clipped"] == 0


def test_parse_elecsys_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="upper_saturation"):
        parse_elecsys_column(pd.Series(["1.0"]), upper_saturation="impute")


def test_extract_records_elecsys_audit(synthetic_covariates: pd.DataFrame) -> None:
    audit = synthetic_covariates.attrs.get("elecsys_audit")
    assert audit is not None
    assert synthetic_covariates.attrs["abeta42_upper_saturation"] == "clip"
    assert audit["abeta42"]["n_lower_stripped"] == 1
    assert audit["abeta42"]["n_upper_stripped"] == 1
    assert audit["abeta42"]["n_upper_clipped"] == 1
    assert audit["abeta42"]["n_input_nan"] == 1  # RID 4
    assert audit["abeta42"]["n_total"] == 4
    for var in ("ttau", "ptau181"):
        assert audit[var]["n_lower_stripped"] == 0
        assert audit[var]["n_upper_stripped"] == 0
        assert audit[var]["n_upper_clipped"] == 0
        assert audit[var]["n_input_nan"] == 1
        assert audit[var]["n_total"] == 4


def test_saturated_values_are_nan() -> None:
    """ADR-0010 regression pin: saturated Elecsys strings recode to NaN.

    Pins the recoding behavior so a future regression to "strip the
    prefix and coerce to float" fails loudly here, not silently in
    the downstream baselines.
    """
    rows = [
        _adnimerge_baseline_row(1, abeta=">1700"),
        _adnimerge_baseline_row(2, tau="<80"),
    ]
    adnimerge = pd.DataFrame(rows)
    cohort = pd.DataFrame({"RID": [1, 2], "event": [1, 0]})

    covariates = extract_covariates_from_tables(adnimerge, cohort, _cfg("nan"))
    by_rid = covariates.set_index("RID")
    assert pd.isna(by_rid.loc[1, "abeta42"])
    assert pd.isna(by_rid.loc[2, "ttau"])

    audit = covariates.attrs["elecsys_audit"]
    assert audit["abeta42"]["n_upper_stripped"] == 1
    assert audit["abeta42"]["n_lower_stripped"] == 0
    assert audit["ttau"]["n_lower_stripped"] == 1
    assert audit["ttau"]["n_upper_stripped"] == 0


# -----------------------------------------------------------------------------
# Aβ42 upper saturation clipped to the bound (ADR-0018).
# -----------------------------------------------------------------------------


def test_abeta42_upper_saturation_clipped(synthetic_covariates: pd.DataFrame) -> None:
    """'>X' becomes X with ``clip``, for Aβ42 only; numbers are unchanged."""
    series = pd.Series([">1700", "> 1700.0", " >1700.0 ", "1234.5", np.nan])
    parsed, audit = parse_elecsys_column(series, upper_saturation="clip")
    assert parsed.iloc[:3].tolist() == [1700.0, 1700.0, 1700.0]
    assert parsed.iloc[3] == pytest.approx(1234.5)
    assert pd.isna(parsed.iloc[4])
    assert audit["n_upper_stripped"] == 3
    assert audit["n_upper_clipped"] == 3

    # Extraction with the project config: RID 3 (">1700.0") is clipped and
    # the other Aβ42 values are parsed as before.
    abeta = synthetic_covariates.set_index("RID")["abeta42"]
    assert abeta.loc[3] == 1700.0
    assert abeta.loc[1] == pytest.approx(900.0)
    assert pd.isna(abeta.loc[4])

    # Total tau and pTau181 keep ADR-0010 even when the Aβ42 mode is clip.
    rows = [
        _adnimerge_baseline_row(1, abeta=">1700", tau=">1300", ptau=">120"),
        _adnimerge_baseline_row(2),
    ]
    covariates = extract_covariates_from_tables(
        pd.DataFrame(rows), pd.DataFrame({"RID": [1, 2], "event": [1, 0]}), _cfg()
    )
    row1 = covariates.set_index("RID").loc[1]
    assert row1["abeta42"] == 1700.0
    assert pd.isna(row1["ttau"])
    assert pd.isna(row1["ptau181"])
    audit_ext = covariates.attrs["elecsys_audit"]
    assert audit_ext["ttau"]["n_upper_stripped"] == 1
    assert audit_ext["ttau"]["n_upper_clipped"] == 0
    assert audit_ext["ptau181"]["n_upper_clipped"] == 0


def test_lower_saturation_still_nan(
    synthetic_covariates: pd.DataFrame, synthetic_covariates_adr0010: pd.DataFrame
) -> None:
    """'<X' strings are NaN in both modes, in the parser and in the table."""
    series = pd.Series(["<8.0", "< 8", "<200"])
    for mode in ("nan", "clip"):
        parsed, audit = parse_elecsys_column(series, upper_saturation=mode)
        assert parsed.isna().all(), mode
        assert audit["n_lower_stripped"] == 3
        assert audit["n_upper_clipped"] == 0
    for table in (synthetic_covariates, synthetic_covariates_adr0010):
        assert pd.isna(table.set_index("RID").loc[2, "abeta42"])  # "<8.0"


def test_saturation_indicator(
    synthetic_covariates: pd.DataFrame, synthetic_covariates_adr0010: pd.DataFrame
) -> None:
    """The flag marks only '>X' Aβ42 strings, whatever the parser mode."""
    for table in (synthetic_covariates, synthetic_covariates_adr0010):
        flag = table.set_index("RID")[ABETA42_SATURATED_HIGH_COLUMN]
        assert flag.dtype == bool
        # RID 3 ">1700.0" is flagged; "<8.0" (RID 2), a number (RID 1) and a
        # source NaN (RID 4) are not.
        assert flag.to_dict() == {1: False, 2: False, 3: True, 4: False}
    # The two tables differ only in abeta42, and only on the flagged rows.
    a = synthetic_covariates.drop(columns="abeta42")
    b = synthetic_covariates_adr0010.drop(columns="abeta42")
    pd.testing.assert_frame_equal(a, b)
    flagged = synthetic_covariates[ABETA42_SATURATED_HIGH_COLUMN]
    pd.testing.assert_series_equal(
        synthetic_covariates.loc[~flagged, "abeta42"],
        synthetic_covariates_adr0010.loc[~flagged, "abeta42"],
    )
    # The parser-level helper agrees and ignores non-string inputs.
    raw = pd.Series([">1700", " > 1700.0", "<8", "1700", 1700.0, np.nan, None])
    assert elecsys_upper_saturated(raw).tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]


def test_abeta42_mode_override_and_missing_key(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    """The mode comes from config; a missing key or unknown mode fails loudly."""
    with pytest.raises(ValueError, match="abeta42_upper_saturation"):
        extract_covariates_from_tables(
            synthetic_adnimerge, synthetic_cohort, _cfg(None)
        )
    with pytest.raises(ValueError, match="upper_saturation"):
        extract_covariates_from_tables(
            synthetic_adnimerge, synthetic_cohort, _cfg("impute")
        )
    # The keyword overrides the config (used for the ADR-0010 table).
    out = extract_covariates_from_tables(
        synthetic_adnimerge,
        synthetic_cohort,
        _cfg("clip"),
        abeta42_upper_saturation="nan",
    )
    assert out.attrs["abeta42_upper_saturation"] == "nan"
    assert pd.isna(out.set_index("RID").loc[3, "abeta42"])


# -----------------------------------------------------------------------------
# Recommended synthetic edge-case tests.
# -----------------------------------------------------------------------------


def test_ptgender_male_maps_to_M(synthetic_covariates: pd.DataFrame) -> None:
    sex = synthetic_covariates.set_index("RID")["sex"]
    assert sex.loc[1] == "F"
    assert sex.loc[2] == "M"
    assert sex.loc[3] == "M"
    assert sex.loc[4] == "F"


def test_unexpected_ptgender_raises(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    bad = synthetic_adnimerge.copy()
    bad.loc[bad["RID"] == 1, "PTGENDER"] = "Other"
    # Avoid the duplicate-baseline-row branch for RID 1 by also masking the
    # m12 visit row to a known sex.
    with pytest.raises(ValueError, match="PTGENDER"):
        extract_covariates_from_tables(bad, synthetic_cohort, _cfg())


def test_duplicate_baseline_row_raises(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    extra = _adnimerge_baseline_row(2, age=75.0, ptgender="Male")
    with_dup = pd.concat(
        [synthetic_adnimerge, pd.DataFrame([extra])], ignore_index=True
    )
    with pytest.raises(ValueError, match="multiple baseline rows"):
        extract_covariates_from_tables(with_dup, synthetic_cohort, _cfg())


def test_missing_baseline_row_raises(
    synthetic_adnimerge: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    # Drop RID 3's baseline row; it is still in the cohort.
    truncated = synthetic_adnimerge[
        ~((synthetic_adnimerge["RID"] == 3) & (synthetic_adnimerge["VISCODE"] == "bl"))
    ].copy()
    with pytest.raises(ValueError, match="without a baseline row"):
        extract_covariates_from_tables(truncated, synthetic_cohort, _cfg())


def test_all_csf_nan_subject_preserved(synthetic_covariates: pd.DataFrame) -> None:
    row4 = synthetic_covariates.set_index("RID").loc[4]
    assert pd.isna(row4["abeta42"])
    assert pd.isna(row4["ttau"])
    assert pd.isna(row4["ptau181"])
    # Subject is NOT dropped from the output.
    assert 4 in synthetic_covariates["RID"].tolist()


# -----------------------------------------------------------------------------
# Schema and missingness report.
# -----------------------------------------------------------------------------


def test_schema_columns(
    synthetic_covariates: pd.DataFrame, synthetic_covariates_adr0010: pd.DataFrame
) -> None:
    assert list(synthetic_covariates.columns) == _EXPECTED_COLUMNS
    assert list(synthetic_covariates_adr0010.columns) == _EXPECTED_COLUMNS


def test_missingness_report_structure(
    synthetic_covariates_adr0010: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    report = make_missingness_report(synthetic_covariates_adr0010, synthetic_cohort)
    assert list(report.columns) == [
        "variable",
        "n_missing",
        "pct_missing",
        "pct_missing_event_1",
        "pct_missing_event_0",
    ]
    assert "event" not in report["variable"].tolist()
    # 12 covariate columns (RID and the derived indicator excluded).
    assert len(report) == 12
    assert ABETA42_SATURATED_HIGH_COLUMN not in report["variable"].tolist()
    abeta = report.set_index("variable").loc["abeta42"]
    # ADR-0010: RID 2 ('<8.0', event=1), RID 3 ('>1700.0', event=0), and
    # RID 4 (input NaN, event=0) all surface as NaN after recoding.
    assert int(abeta["n_missing"]) == 3
    assert float(abeta["pct_missing_event_1"]) == pytest.approx(50.0)
    assert float(abeta["pct_missing_event_0"]) == pytest.approx(100.0)


def test_missingness_report_clip_mode(
    synthetic_covariates: pd.DataFrame, synthetic_cohort: pd.DataFrame
) -> None:
    """ADR-0018: the clipped '>1700.0' (RID 3) no longer counts as missing."""
    report = make_missingness_report(synthetic_covariates, synthetic_cohort)
    abeta = report.set_index("variable").loc["abeta42"]
    # RID 2 ('<8.0', event=1) and RID 4 (input NaN, event=0) remain NaN.
    assert int(abeta["n_missing"]) == 2
    assert float(abeta["pct_missing_event_1"]) == pytest.approx(50.0)
    assert float(abeta["pct_missing_event_0"]) == pytest.approx(50.0)


# -----------------------------------------------------------------------------
# Integration-style check against the real ADNI delivery.
# -----------------------------------------------------------------------------


def _adni_dir() -> Path | None:
    raw = os.environ.get("ADNI_DATA_DIR")
    if not raw:
        return None
    path = Path(raw)
    return path if path.exists() else None


def _cohort_parquet_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "interim" / "cohort.parquet"


@pytest.mark.skipif(
    _adni_dir() is None or not _cohort_parquet_path().exists(),
    reason="ADNI_DATA_DIR or data/interim/cohort.parquet missing",
)
def test_real_cohort_has_339_rows() -> None:
    """Covariates table aligns to the ADR-0009 canonical cohort (N=339).

    ADR-0009 supersedes ADR-0007's N=338 count after one subject was
    confirmed to sit exactly on the 730-day filter B boundary.
    """
    adni_dir = _adni_dir()
    assert adni_dir is not None  # for type-checkers
    adnimerge_csv = adni_dir / "ADNIMERGE_27Apr2026.csv"
    cohort_path = _cohort_parquet_path()
    if not adnimerge_csv.exists():
        pytest.skip("ADNIMERGE snapshot file not present")

    cfg = OmegaConf.create(
        {
            "files": {
                "adnimerge": str(adnimerge_csv),
            },
            "cohort": {
                "baseline_visit_code": "bl",
                "adnimerge_visit_col": "VISCODE",
            },
            "covariates": {"abeta42_upper_saturation": "clip"},
            "outputs": {
                "cohort_parquet": str(cohort_path),
            },
        }
    )
    covariates = extract_baseline_covariates(cfg)
    cohort = pd.read_parquet(cohort_path)

    # The cohort builder expects N=339 ± 2 (ADR-0009); the covariates
    # table must have one row per cohort RID, whatever that final count is.
    assert abs(len(cohort) - 339) <= 2, f"cohort N={len(cohort)} (expected 339 ± 2)"
    assert len(covariates) == len(cohort)
    assert set(covariates["RID"].tolist()) == set(cohort["RID"].astype(int).tolist())
    assert list(covariates.columns) == _EXPECTED_COLUMNS


def _interim_path(name: str) -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "interim" / name


@pytest.mark.skipif(
    not _interim_path("covariates_baseline.parquet").exists()
    or not _interim_path("covariates_baseline_adr0010.parquet").exists(),
    reason="covariate tables not written (run 01b_extract_covariates)",
)
def test_real_abeta42_clipping() -> None:
    """The written tables: 47 Aβ42 values at 1700.0, the rest unchanged.

    Every assertion is on a count or a plain bool computed beforehand, so a
    failure prints no participant-level value.
    """
    main = pd.read_parquet(_interim_path("covariates_baseline.parquet"))
    old = pd.read_parquet(_interim_path("covariates_baseline_adr0010.parquet"))
    shape = tuple(main.shape)
    assert shape == (339, 14)
    same_columns = list(main.columns) == _EXPECTED_COLUMNS == list(old.columns)
    assert same_columns, "column lists differ from the expected schema"

    flagged = main[ABETA42_SATURATED_HIGH_COLUMN].to_numpy(dtype=bool)
    a_new = main["abeta42"].to_numpy(dtype=float)
    a_old = old["abeta42"].to_numpy(dtype=float)
    n_flagged = int(flagged.sum())
    n_at_1700 = int((a_new == 1700.0).sum())
    n_flagged_at_1700 = int((a_new[flagged] == 1700.0).sum())
    n_nan_new = int(np.isnan(a_new).sum())
    n_nan_old = int(np.isnan(a_old).sum())
    n_flagged_nan_old = int(np.isnan(a_old[flagged]).sum())
    assert (n_flagged, n_at_1700, n_flagged_at_1700) == (47, 47, 47)
    assert (n_nan_new, n_nan_old, n_flagged_nan_old) == (0, 47, 47)

    others_equal = bool(
        main.drop(columns="abeta42").equals(old.drop(columns="abeta42"))
    )
    assert others_equal, "tables differ outside abeta42"
    unflagged_equal = bool(
        np.array_equal(a_new[~flagged], a_old[~flagged], equal_nan=True)
    )
    assert unflagged_equal, "abeta42 differs on unflagged rows"
