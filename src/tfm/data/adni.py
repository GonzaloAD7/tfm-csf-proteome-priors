"""ADNI cohort construction and baseline covariate extraction.

Implements the inclusion logic specified in ADR-0003 (CSF SomaScan as primary
input) and ADR-0007 (filter B: ≥24 months follow-up for censored subjects only,
converters kept regardless). The event source is the longitudinal ``DX`` column
in ADNIMERGE; ``DXCHANGE`` and ``CONVERSION_TIME`` are deliberately ignored
(outcome-derived variables are never used as features).

Baseline covariates are extracted from the same ADNIMERGE snapshot,
restricted to the cohort's RIDs and the ``VISCODE2 == 'bl'`` row per subject.
CSF Aβ42 / tTau / pTau181 are pulled from the Elecsys immunoassay columns
(``ABETA``, ``TAU``, ``PTAU``) per ADR-0003; aptamer-derived equivalents from
the SomaScan run are deliberately *not* used here, to keep the proteomic
vector and the immunoassay biomarkers as distinct features in the ablation.
Assay-saturated strings follow ADR-0010 (NaN), except Aβ42 values reported
as ``>1700``, clipped to the bound per ADR-0018 and flagged in
``abeta42_saturated_high``. No imputation, normalization, or feature
selection happens at extraction time — those live in fold-level code
downstream.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from tfm.utils.logging import get_logger

logger = get_logger(__name__)


# ADR-0010: Elecsys assay-saturated CSF biomarker values (e.g. "<8", ">1700",
# "> 1700.0") are recoded to NaN by the parser. ADR-0018 supersedes this for
# upper-bound Aβ42 only: with ``upper_saturation="clip"`` a ">X" string
# becomes the bound X. The pattern is matched after stripping whitespace.
ELECSYS_SATURATED_PATTERN: re.Pattern[str] = re.compile(r"^[<>]\s*-?\d+(\.\d+)?$")

# Handling of upper-bound saturated strings (">X"): "nan" is ADR-0010, "clip"
# is ADR-0018. Lower-bound strings ("<X") are NaN in both modes.
ELECSYS_UPPER_SATURATION_MODES: tuple[str, ...] = ("nan", "clip")

# Config key (inside the ``data`` config) that sets the Aβ42 mode (ADR-0018).
ABETA42_UPPER_SATURATION_KEY: str = "covariates.abeta42_upper_saturation"

# Boolean column flagging Aβ42 values reported as ">X" in the source (task
# 3.9). Kept for the exploratory indicator sensitivity only (ADR-0018 item 4).
ABETA42_SATURATED_HIGH_COLUMN: str = "abeta42_saturated_high"


# ADNIMERGE columns that must be present before covariate extraction can run.
# Any rename in a future ADNIMERGE snapshot triggers a loud failure rather
# than silently producing an all-NaN column.
_REQUIRED_ADNIMERGE_COLUMNS: tuple[str, ...] = (
    "RID",
    "VISCODE",
    "AGE",
    "PTGENDER",
    "PTEDUCAT",
    "APOE4",
    "MMSE",
    "CDRSB",
    "ADAS13",
    "FAQ",
    "RAVLT_immediate",
    "ABETA",
    "TAU",
    "PTAU",
)

# Canonical covariate column order in the saved parquet.
_COVARIATE_COLUMNS: tuple[str, ...] = (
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
    ABETA42_SATURATED_HIGH_COLUMN,
)

# Derived indicator columns: never missing, so excluded from the missingness
# report (they describe another column, not a measured covariate).
_INDICATOR_COLUMNS: tuple[str, ...] = (ABETA42_SATURATED_HIGH_COLUMN,)

# Map source ADNIMERGE columns to canonical covariate names. Keys are kept in
# the order in which they should appear in the output.
_ADNIMERGE_TO_CANONICAL: dict[str, str] = {
    "AGE": "age",
    "PTEDUCAT": "education",
    "APOE4": "apoe4",
    "MMSE": "mmse",
    "CDRSB": "cdrsb",
    "ADAS13": "adas13",
    "FAQ": "faq",
    "RAVLT_immediate": "ravlt_immediate",
}

# Elecsys CSF columns (raw ADNIMERGE name -> canonical covariate name).
_ELECSYS_COLUMNS: dict[str, str] = {
    "ABETA": "abeta42",
    "TAU": "ttau",
    "PTAU": "ptau181",
}

# Accepted PTGENDER raw values and the on-disk encoding used downstream.
_PTGENDER_MAP: dict[str, str] = {"Male": "M", "Female": "F"}


_FINAL_COLUMNS: tuple[str, ...] = (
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
)


def build_cohort_from_tables(
    adnimerge: pd.DataFrame,
    somascan_baseline_rids: set[int],
    cfg: DictConfig,
) -> pd.DataFrame:
    """Compute the ADNI cohort from in-memory tables.

    Pure function; performs no I/O. The unit tests in ``tests/test_cohort.py``
    exercise this function directly with synthetic fixtures.

    Args:
        adnimerge: ADNIMERGE longitudinal table. Must contain ``RID``,
            ``EXAMDATE``, ``DX_bl``, ``DX``, and the visit code column named
            in ``cfg.cohort.adnimerge_visit_col``.
        somascan_baseline_rids: Set of integer ``RID`` values that have a
            CSF SomaScan sample at baseline (``VISCODE2 == 'bl'``).
        cfg: Hydra config exposing ``cohort.baseline_dx_allowed``,
            ``cohort.min_censored_followup_days``,
            ``cohort.baseline_visit_code``, and
            ``cohort.adnimerge_visit_col``.

    Returns:
        Cohort dataframe with the schema enumerated in ``_FINAL_COLUMNS``.
        One row per retained ``RID``. Filter B has been applied.
    """
    visit_col = str(cfg.cohort.adnimerge_visit_col)
    baseline_code = str(cfg.cohort.baseline_visit_code)
    allowed_dx = set(cfg.cohort.baseline_dx_allowed)
    min_censored_days = int(cfg.cohort.min_censored_followup_days)

    df = adnimerge.copy()
    df["RID"] = df["RID"].astype(int)
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df = df.sort_values(["RID", "EXAMDATE"], kind="mergesort").reset_index(drop=True)

    # Identify baseline rows. Each subject contributes at most one baseline row;
    # if duplicates appear in ADNIMERGE we keep the earliest by EXAMDATE
    # (sort is already stable above).
    baseline_rows = df[df[visit_col] == baseline_code].drop_duplicates(
        subset="RID", keep="first"
    )

    eligible_dx = baseline_rows["DX_bl"].isin(allowed_dx)
    baseline_eligible = baseline_rows.loc[eligible_dx, ["RID", "EXAMDATE", "DX_bl"]]
    baseline_eligible = baseline_eligible.rename(
        columns={"EXAMDATE": "baseline_date", "DX_bl": "baseline_dx"}
    )

    n_baseline_dx = len(baseline_eligible)
    logger.info(
        "Baseline subjects with DX_bl in %s: %d", sorted(allowed_dx), n_baseline_dx
    )

    # Keep only subjects with a baseline CSF SomaScan sample.
    in_somascan = baseline_eligible["RID"].isin(somascan_baseline_rids)
    baseline_eligible = baseline_eligible.loc[in_somascan].reset_index(drop=True)
    logger.info(
        "After CSF SomaScan baseline filter: %d (dropped %d)",
        len(baseline_eligible),
        n_baseline_dx - int(in_somascan.sum()),
    )

    # Restrict ADNIMERGE to retained RIDs and post-baseline visits, sorted by date.
    rid_to_baseline = dict(
        zip(
            baseline_eligible["RID"],
            baseline_eligible["baseline_date"],
            strict=True,
        )
    )
    visits = df[df["RID"].isin(rid_to_baseline)].copy()
    visits["baseline_date"] = visits["RID"].map(rid_to_baseline)
    post_baseline_mask = visits["EXAMDATE"] > visits["baseline_date"]
    post_baseline = visits.loc[post_baseline_mask].copy()

    records: list[dict[str, object]] = []
    no_post_baseline_dx = 0

    for rid, baseline_date in rid_to_baseline.items():
        subj = post_baseline[post_baseline["RID"] == rid]
        subj_with_dx = subj[subj["DX"].notna()]
        n_followup_visits = int(len(subj_with_dx))

        had_reversion = bool((subj_with_dx["DX"] == "CN").any())
        dementia_visits = subj_with_dx[subj_with_dx["DX"] == "Dementia"]

        if not dementia_visits.empty:
            event = 1
            event_date = dementia_visits["EXAMDATE"].min()
            time_days = (event_date - baseline_date).days
            last_visit_date = event_date
            last_dx_observed = "Dementia"
        elif not subj_with_dx.empty:
            event = 0
            last_row = subj_with_dx.iloc[-1]
            last_visit_date = last_row["EXAMDATE"]
            time_days = (last_visit_date - baseline_date).days
            last_dx_observed = str(last_row["DX"])
        else:
            event = 0
            last_visit_date = baseline_date
            time_days = 0
            last_dx_observed = ""
            no_post_baseline_dx += 1

        records.append(
            {
                "RID": int(rid),
                "last_visit_date": last_visit_date,
                "event": int(event),
                "time_to_event_days": int(time_days),
                "n_followup_visits": n_followup_visits,
                "had_reversion": had_reversion,
                "last_dx_observed": last_dx_observed,
            }
        )

    survival = pd.DataFrame.from_records(records)
    cohort = baseline_eligible.merge(survival, on="RID", how="inner", validate="1:1")
    cohort["has_somascan"] = True

    logger.info(
        "Pre-filter survival: N=%d, events=%d, no-post-baseline-DX=%d",
        len(cohort),
        int(cohort["event"].sum()),
        no_post_baseline_dx,
    )

    # Filter B (ADR-0007): converters kept regardless; censored need ≥ threshold.
    keep_mask = (cohort["event"] == 1) | (
        (cohort["event"] == 0) & (cohort["time_to_event_days"] >= min_censored_days)
    )
    dropped = cohort.loc[~keep_mask].copy()
    cohort = cohort.loc[keep_mask].copy()

    logger.info(
        "Filter B (>=%d days for censored): kept %d, dropped %d (%d censored).",
        min_censored_days,
        len(cohort),
        len(dropped),
        int((dropped["event"] == 0).sum()),
    )

    cohort = cohort[list(_FINAL_COLUMNS)].sort_values("RID").reset_index(drop=True)
    cohort.attrs["dropped_followup_days"] = dropped.loc[
        dropped["event"] == 0, "time_to_event_days"
    ].tolist()
    cohort.attrs["no_post_baseline_dx"] = no_post_baseline_dx
    return cohort


def build_cohort(cfg: DictConfig) -> pd.DataFrame:
    """Load ADNI tables and build the cohort.

    Reads ADNIMERGE and the Cruchaga CSF SomaScan matrix from the paths in
    ``cfg.files``, derives the set of RIDs with a baseline SomaScan sample, and
    delegates the cohort logic to :func:`build_cohort_from_tables`.

    Args:
        cfg: Hydra config with ``files.adnimerge``, ``files.somascan_matrix``
            and the ``cohort`` block consumed by
            :func:`build_cohort_from_tables`.

    Returns:
        Cohort dataframe with the canonical schema.
    """
    adnimerge_path = Path(cfg.files.adnimerge)
    somascan_path = Path(cfg.files.somascan_matrix)
    logger.info("Loading ADNIMERGE from %s", adnimerge_path)
    adnimerge = pd.read_csv(adnimerge_path, low_memory=False)

    logger.info("Loading SomaScan matrix metadata from %s", somascan_path)
    somascan_meta_cols = ["RID", str(cfg.cohort.somascan_visit_col)]
    somascan = pd.read_csv(somascan_path, usecols=somascan_meta_cols, low_memory=False)
    somascan["RID"] = somascan["RID"].astype(int)
    somascan_baseline_rids = set(
        somascan.loc[
            somascan[str(cfg.cohort.somascan_visit_col)]
            == str(cfg.cohort.baseline_visit_code),
            "RID",
        ].tolist()
    )
    logger.info(
        "CSF SomaScan baseline RIDs: %d unique subjects", len(somascan_baseline_rids)
    )

    return build_cohort_from_tables(adnimerge, somascan_baseline_rids, cfg)


# -----------------------------------------------------------------------------
# Baseline covariate extraction
# -----------------------------------------------------------------------------


def _check_upper_saturation_mode(mode: str) -> str:
    """Return ``mode`` if it is one of :data:`ELECSYS_UPPER_SATURATION_MODES`."""
    if mode not in ELECSYS_UPPER_SATURATION_MODES:
        raise ValueError(
            f"Unknown upper_saturation mode {mode!r}; expected one of "
            f"{list(ELECSYS_UPPER_SATURATION_MODES)} ('nan' = ADR-0010, "
            "'clip' = ADR-0018)."
        )
    return mode


def parse_elecsys_column(
    values: pd.Series, *, upper_saturation: str = "nan"
) -> tuple[pd.Series, dict[str, int]]:
    """Parse Roche Elecsys CSF assay values and recode saturated readings.

    Some Elecsys measurements arrive as strings encoding assay-range
    saturation (e.g. ``"<8"`` for below-detection, ``">1700"`` for
    above-detection). Lower-bound strings (``"<X"``) always become NaN
    (**ADR-0010**), so they participate in fold-level imputation alongside
    any other missing covariate. Upper-bound strings (``">X"``) depend on
    ``upper_saturation``: ``"nan"`` maps them to NaN (ADR-0010, the default,
    kept for total tau and pTau181), ``"clip"`` maps them to the bound ``X``
    as a float (**ADR-0018**, Aβ42 only). The audit return reports the
    per-column saturation counts so the recoding remains fully traceable.
    Numeric strings within the linear assay range are coerced to float;
    truly missing inputs (NaN, empty, or whitespace-only) remain NaN.
    Anything that matches neither rule raises ``ValueError`` rather than
    being silently coerced.

    Args:
        values: Raw column from ADNIMERGE, typically of object dtype with a
            mixture of float-like and string entries.
        upper_saturation: ``"nan"`` (ADR-0010) or ``"clip"`` (ADR-0018).

    Returns:
        A tuple ``(parsed, audit)`` where ``parsed`` is a float Series with
        NaN preserved and the same index as ``values``, and ``audit`` is a
        ``dict`` with integer counts under the keys ``n_lower_stripped``,
        ``n_upper_stripped`` (lower-bound ``<`` and upper-bound ``>``
        saturated strings encountered, counted whatever the mode),
        ``n_upper_clipped`` (upper-bound strings replaced by their bound;
        0 unless ``upper_saturation="clip"``), ``n_input_nan`` (NaN/empty
        inputs before parsing), and ``n_total`` (total values seen). The
        pre-parse NaN count makes it possible to distinguish a
        saturation-induced NaN from a source-level missing value when
        reading the audit log.

    Raises:
        ValueError: If ``upper_saturation`` is not a known mode, or if a
            value matches neither the saturated pattern nor a clean numeric
            string. Surfacing the latter loudly is required by ADR-0010 so
            a future ADNIMERGE format change cannot silently coerce
            unexpected entries.
    """
    clip_upper = _check_upper_saturation_mode(upper_saturation) == "clip"
    n_lower = 0
    n_upper = 0
    n_clipped = 0
    n_input_nan = int(pd.isna(values).sum() + (values.astype(object) == "").sum())
    parsed_values: list[float] = []
    column_label = values.name if values.name is not None else "<unnamed>"

    for raw in values:
        if raw is None:
            parsed_values.append(float("nan"))
            continue
        if isinstance(raw, (int, float)):
            value = float(raw)
            parsed_values.append(value if not math.isnan(value) else float("nan"))
            continue

        text = str(raw).strip()
        if not text or text.lower() == "nan":
            parsed_values.append(float("nan"))
            continue

        if ELECSYS_SATURATED_PATTERN.match(text):
            if text.startswith("<"):
                # ADR-0010: lower-bound values are recoded to NaN in every mode.
                n_lower += 1
                parsed_values.append(float("nan"))
            elif clip_upper:
                # ADR-0018: the upper bound itself, e.g. ">1700" -> 1700.0.
                n_upper += 1
                n_clipped += 1
                parsed_values.append(float(text[1:].strip()))
            else:
                # ADR-0010: upper-bound values are recoded to NaN.
                n_upper += 1
                parsed_values.append(float("nan"))
            continue

        try:
            parsed_values.append(float(text))
        except ValueError as exc:
            raise ValueError(
                f"Unexpected Elecsys value {raw!r} in column {column_label!r}: "
                "not a clean numeric string and not a saturated value matching "
                "the ADR-0010 pattern '^[<>]\\s*-?\\d+(\\.\\d+)?$'."
            ) from exc

    parsed = pd.Series(parsed_values, index=values.index, dtype=float)
    audit = {
        "n_lower_stripped": n_lower,
        "n_upper_stripped": n_upper,
        "n_upper_clipped": n_clipped,
        "n_input_nan": n_input_nan,
        "n_total": int(len(values)),
    }
    return parsed, audit


def elecsys_upper_saturated(values: pd.Series) -> pd.Series:
    """Flag the Elecsys values reported as upper-bound saturated (``">X"``).

    The flag describes how the source reported the value, not the value
    itself: missing inputs (NaN, empty) and in-range numbers are ``False``.
    It is the same whatever the parser mode, so the ADR-0010 and ADR-0018
    tables carry an identical indicator.

    Args:
        values: Raw column from ADNIMERGE.

    Returns:
        A boolean Series with the index of ``values``.
    """
    flags = [
        isinstance(raw, str)
        and bool(ELECSYS_SATURATED_PATTERN.match(raw.strip()))
        and raw.strip().startswith(">")
        for raw in values
    ]
    return pd.Series(flags, index=values.index, dtype=bool)


def _resolve_abeta42_mode(cfg: DictConfig, override: str | None) -> str:
    """Return the Aβ42 upper-saturation mode: ``override`` or the config key."""
    if override is not None:
        return _check_upper_saturation_mode(override)
    mode = OmegaConf.select(cfg, ABETA42_UPPER_SATURATION_KEY)
    if mode is None:
        raise ValueError(
            f"Config key {ABETA42_UPPER_SATURATION_KEY!r} is missing; it sets "
            "how Aβ42 values reported as '>X' are parsed ('clip' per "
            "ADR-0018, 'nan' per ADR-0010). See configs/data/adni.yaml."
        )
    return _check_upper_saturation_mode(str(mode))


def extract_covariates_from_tables(
    adnimerge: pd.DataFrame,
    cohort: pd.DataFrame,
    cfg: DictConfig,
    *,
    abeta42_upper_saturation: str | None = None,
) -> pd.DataFrame:
    """Extract baseline covariates for the cohort from in-memory tables.

    Pure function; performs no I/O. Validates required ADNIMERGE columns,
    selects the baseline visit row per cohort RID, parses Elecsys CSF
    biomarkers (ADR-0003), and returns the canonical 14-column table sorted
    by ``RID``: ``RID``, the 12 covariates and the boolean
    ``abeta42_saturated_high``. Aborts loudly on any structural problem
    (missing columns, duplicated baseline rows, missing baseline rows,
    unexpected ``PTGENDER`` values) rather than silently coercing them to
    NaN.

    Aβ42 values reported as ``">X"`` follow the config key
    ``covariates.abeta42_upper_saturation`` (``"clip"`` per ADR-0018, the
    project setting, or ``"nan"`` per ADR-0010); total tau and pTau181
    always keep ADR-0010 (saturated strings become NaN).
    ``abeta42_saturated_high`` flags the Aβ42 values reported as ``">X"``
    in either mode (exploratory indicator sensitivity, ADR-0018 item 4).

    The Elecsys parser audit (``n_lower_stripped`` / ``n_upper_stripped`` /
    ``n_upper_clipped`` per CSF variable) is attached to the returned
    dataframe via ``df.attrs['elecsys_audit']``, and the Aβ42 mode via
    ``df.attrs['abeta42_upper_saturation']``, so the orchestration script
    can log them without re-parsing.

    Args:
        adnimerge: ADNIMERGE longitudinal dataframe. Must contain every
            column listed in :data:`_REQUIRED_ADNIMERGE_COLUMNS`.
        cohort: Cohort dataframe with at least ``RID`` and
            ``event``. ``event`` is read here only for downstream reporting
            and is *not* propagated into the covariates output.
        cfg: Hydra ``data`` config exposing ``cohort.adnimerge_visit_col``,
            ``cohort.baseline_visit_code`` and, unless
            ``abeta42_upper_saturation`` is given,
            ``covariates.abeta42_upper_saturation``.
        abeta42_upper_saturation: Overrides the config key (``"nan"`` or
            ``"clip"``); used to build the ADR-0010 sensitivity table.

    Returns:
        Covariates dataframe with the schema in :data:`_COVARIATE_COLUMNS`,
        one row per cohort RID, sorted by ``RID``.

    Raises:
        ValueError: If the Aβ42 mode is missing or unknown, if ADNIMERGE
            lacks required columns, if any cohort RID has zero or multiple
            baseline rows, or if ``PTGENDER`` contains values outside the
            accepted set.
    """
    abeta42_mode = _resolve_abeta42_mode(cfg, abeta42_upper_saturation)
    missing_cols = [
        c for c in _REQUIRED_ADNIMERGE_COLUMNS if c not in adnimerge.columns
    ]
    if missing_cols:
        raise ValueError(
            "ADNIMERGE is missing required columns for covariate extraction: "
            f"{missing_cols}. Likely cause: snapshot rename or partial export."
        )

    visit_col = str(cfg.cohort.adnimerge_visit_col)
    baseline_code = str(cfg.cohort.baseline_visit_code)
    cohort_rids = set(cohort["RID"].astype(int).tolist())

    df = adnimerge.copy()
    df["RID"] = df["RID"].astype(int)
    baseline_rows = df.loc[
        (df[visit_col] == baseline_code) & df["RID"].isin(cohort_rids)
    ].copy()

    rid_counts = baseline_rows["RID"].value_counts()
    duplicated = sorted(rid_counts[rid_counts > 1].index.astype(int).tolist())
    if duplicated:
        raise ValueError(
            "Cohort RIDs with multiple baseline rows in ADNIMERGE: "
            f"{duplicated}. Refusing to silently pick the first."
        )

    missing_baseline = sorted(cohort_rids - set(baseline_rows["RID"].astype(int)))
    if missing_baseline:
        raise ValueError(
            "Cohort RIDs without a baseline row in ADNIMERGE: "
            f"{missing_baseline}. Cohort and ADNIMERGE are out of sync."
        )

    logger.info(
        "Cohort=%d, baseline rows matched=%d (one per RID).",
        len(cohort_rids),
        len(baseline_rows),
    )

    unexpected_sex = set(baseline_rows["PTGENDER"].dropna().astype(str).unique()) - set(
        _PTGENDER_MAP.keys()
    )
    if unexpected_sex:
        raise ValueError(
            "Unexpected PTGENDER values found: "
            f"{sorted(unexpected_sex)}. Expected one of "
            f"{sorted(_PTGENDER_MAP.keys())}."
        )

    out = pd.DataFrame({"RID": baseline_rows["RID"].astype(int).to_numpy()})

    for src, dst in _ADNIMERGE_TO_CANONICAL.items():
        out[dst] = baseline_rows[src].to_numpy()

    sex_mapped = baseline_rows["PTGENDER"].map(_PTGENDER_MAP)
    out["sex"] = pd.Categorical(sex_mapped.to_numpy(), categories=["M", "F"])

    elecsys_audit: dict[str, dict[str, int]] = {}
    for src, dst in _ELECSYS_COLUMNS.items():
        # ADR-0018: only Aβ42 may clip; total tau and pTau181 keep ADR-0010.
        mode = abeta42_mode if dst == "abeta42" else "nan"
        raw = baseline_rows[src].reset_index(drop=True)
        parsed, audit = parse_elecsys_column(raw, upper_saturation=mode)
        out[dst] = parsed.to_numpy()
        elecsys_audit[dst] = audit
        if dst == "abeta42":
            out[ABETA42_SATURATED_HIGH_COLUMN] = elecsys_upper_saturated(raw).to_numpy()

    out["age"] = out["age"].astype(float)
    out["education"] = pd.array(out["education"], dtype="Int64")
    out["apoe4"] = pd.array(out["apoe4"], dtype="Int64")
    for col in ("mmse", "cdrsb", "adas13", "faq", "ravlt_immediate"):
        out[col] = out[col].astype(float)

    out = out[list(_COVARIATE_COLUMNS)].sort_values("RID").reset_index(drop=True)
    out.attrs["elecsys_audit"] = elecsys_audit
    out.attrs["abeta42_upper_saturation"] = abeta42_mode
    return out


def extract_baseline_covariates(
    cfg: DictConfig, *, abeta42_upper_saturation: str | None = None
) -> pd.DataFrame:
    """Load ADNIMERGE and the cohort, then extract covariates.

    Args:
        cfg: Hydra ``data`` config with ``files.adnimerge``,
            ``outputs.cohort_parquet`` and the ``cohort`` and ``covariates``
            blocks consumed by :func:`extract_covariates_from_tables`.
        abeta42_upper_saturation: Optional override of
            ``covariates.abeta42_upper_saturation`` (``"nan"`` or ``"clip"``).

    Returns:
        The same dataframe :func:`extract_covariates_from_tables` returns,
        with the Elecsys audit attached via ``df.attrs['elecsys_audit']``.
    """
    adnimerge_path = Path(cfg.files.adnimerge)
    cohort_path = Path(cfg.outputs.cohort_parquet)

    logger.info("Loading ADNIMERGE from %s", adnimerge_path)
    adnimerge = pd.read_csv(adnimerge_path, low_memory=False)

    logger.info("Loading cohort from %s", cohort_path)
    cohort = pd.read_parquet(cohort_path)

    return extract_covariates_from_tables(
        adnimerge, cohort, cfg, abeta42_upper_saturation=abeta42_upper_saturation
    )


def make_missingness_report(
    covariates: pd.DataFrame, cohort: pd.DataFrame
) -> pd.DataFrame:
    """Compute per-variable missingness, stratified by event class.

    The ``event`` column from the cohort is consumed *only* to split the
    missingness rates between converters (event=1) and censored subjects
    (event=0). It is never written to the covariates parquet and is never
    used as a feature.

    Args:
        covariates: Covariate table from
            :func:`extract_covariates_from_tables`. Must contain ``RID``.
        cohort: Cohort dataframe with ``RID`` and ``event``.

    Returns:
        Dataframe with one row per covariate column (``RID`` and the derived
        indicator columns, such as ``abeta42_saturated_high``, excluded) and
        columns ``variable``, ``n_missing``, ``pct_missing``,
        ``pct_missing_event_1``, ``pct_missing_event_0``. Percentages are
        reported on a 0-100 scale.
    """
    merged = covariates.merge(
        cohort[["RID", "event"]].astype({"RID": int, "event": int}),
        on="RID",
        how="inner",
        validate="1:1",
    )

    n_total = len(merged)
    n_event_1 = int((merged["event"] == 1).sum())
    n_event_0 = int((merged["event"] == 0).sum())

    cov_cols = [
        c for c in covariates.columns if c != "RID" and c not in _INDICATOR_COLUMNS
    ]

    rows: list[dict[str, object]] = []
    for col in cov_cols:
        col_missing = merged[col].isna()
        n_missing = int(col_missing.sum())
        pct = 100.0 * n_missing / n_total if n_total else 0.0
        n_missing_e1 = int(col_missing[merged["event"] == 1].sum())
        n_missing_e0 = int(col_missing[merged["event"] == 0].sum())
        pct_e1 = 100.0 * n_missing_e1 / n_event_1 if n_event_1 else 0.0
        pct_e0 = 100.0 * n_missing_e0 / n_event_0 if n_event_0 else 0.0
        rows.append(
            {
                "variable": col,
                "n_missing": n_missing,
                "pct_missing": pct,
                "pct_missing_event_1": pct_e1,
                "pct_missing_event_0": pct_e0,
            }
        )

    return pd.DataFrame(rows)
