"""Outcomes built from ADNIMERGE: converter follow-up and decline.

Two outcomes need ADNIMERGE beyond what ``cohort.parquet`` holds:

* **Converters' censoring time C_i** for the interval formulation of TabPFN
  (ADR-0023 item 7). The cohort builder stops a converter's follow-up at the
  conversion, so C_i comes from the visits after it
  (:func:`converter_followup`). Censored patients keep C_i = T_i.
* **Rate of decline** (ADR-0017 item 6): each
  patient's own least-squares slope of CDR-SB on time over the first 4 years,
  with at least 3 visits (:func:`cdrsb_slopes`), plus the exploratory ADAS13,
  hippocampal-volume and all-visits variants (:func:`decline_slopes`) and the
  shrunken slopes of a mixed model fitted on train patients only
  (:func:`fit_mixed_slopes`).

It also implements an informative-censoring check:
the follow-up converters keep after converting is compared with the
follow-up that non-converters still have at the same time since baseline,
from the reverse Kaplan–Meier of censoring (:func:`residual_followup`,
:func:`summarize_residual_followup`).

Conventions:

* **Time.** Days are ``(EXAMDATE − baseline EXAMDATE).days``, the cohort
  builder's arithmetic (:func:`tfm.data.adni.build_cohort_from_tables`);
  years are days / 365.25, which matches ADNIMERGE's ``Years_bl`` to within
  1e-4 years in the 27 April 2026 snapshot.
* **Visit.** For follow-up, a visit is a post-baseline ADNIMERGE row with a
  non-missing ``DX``: the same definition the cohort builder uses for the
  censored patients' T_i, so C_i means the same thing in both groups. Rows
  without ``DX`` are mostly interim visits (m03, m18, m30, …) with no
  clinical assessment.
* **Slopes** use every row with a non-missing value of the measure, so a
  visit without ``DX`` but with a CDR-SB counts for the slope.

Every function is pure (no I/O). Nothing here reads the proteome: the module
builds outcomes only and is allowed before G0 (ADR-0017, ADR-0028).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sksurv.nonparametric import kaplan_meier_estimator
from statsmodels.regression.mixed_linear_model import MixedLM

FloatArray = npt.NDArray[np.float64]

# Days per year for the slope time axis (ADNIMERGE's ``Years_bl`` uses it).
DAYS_PER_YEAR: float = 365.25

# Decline measures: canonical name -> ADNIMERGE column. CDR-SB is the primary
# outcome of OE4; ADAS13 and hippocampal volume (FreeSurfer, mm³) are the
# exploratory variants.
DECLINE_MEASURES: dict[str, str] = {
    "cdrsb": "CDRSB",
    "adas13": "ADAS13",
    "hippocampus": "Hippocampus",
}

# Rules for a converter's censoring time C_i (censored patients: C_i = T_i).
# "last_visit": the converter's last post-baseline visit with a DX.
# "phase_end": the end of the ADNI phase (COLPROT) of that last visit, taken
#   as the latest EXAMDATE recorded under that COLPROT in ADNIMERGE.
# "data_end": the latest EXAMDATE of the ADNIMERGE snapshot (data freeze).
CONVERTER_CENSORING_RULES: tuple[str, ...] = ("last_visit", "phase_end", "data_end")

# Column of the follow-up table that holds C_i under each rule.
CENSOR_COLUMNS: dict[str, str] = {
    rule: f"c_{rule}_days" for rule in CONVERTER_CENSORING_RULES
}

_COHORT_COLUMNS: tuple[str, ...] = (
    "RID",
    "baseline_date",
    "event",
    "time_to_event_days",
)


# -----------------------------------------------------------------------------
# ADNIMERGE helpers
# -----------------------------------------------------------------------------


def _require_columns(df: pd.DataFrame, columns: Iterable[str], what: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{what} lacks the columns {missing}.")


def _adnimerge_dates(adnimerge: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Copy of the needed columns with integer RID and parsed EXAMDATE."""
    _require_columns(adnimerge, ["RID", "EXAMDATE", *columns], "ADNIMERGE")
    keep = list(dict.fromkeys(["RID", "EXAMDATE", *columns]))
    df = adnimerge[keep].copy()
    df["RID"] = df["RID"].astype(int)
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="raise")
    return df


def baseline_exam_dates(
    adnimerge: pd.DataFrame,
    *,
    visit_col: str = "VISCODE",
    baseline_code: str = "bl",
) -> pd.Series:
    """EXAMDATE of each RID's baseline visit.

    Args:
        adnimerge: ADNIMERGE table with ``RID``, ``EXAMDATE`` and ``visit_col``.
        visit_col: Visit-code column (``VISCODE`` in the 27 April 2026
            snapshot; ``configs/data/adni.yaml::cohort.adnimerge_visit_col``).
        baseline_code: Code of the baseline visit.

    Returns:
        Series of ``datetime64`` indexed by ``RID``. If a RID has several
        baseline rows, the earliest one is kept (as in the cohort builder).
    """
    df = _adnimerge_dates(adnimerge, [visit_col])
    bl = df[df[visit_col] == baseline_code].sort_values(
        ["RID", "EXAMDATE"], kind="mergesort"
    )
    dates = bl.drop_duplicates("RID", keep="first").set_index("RID")["EXAMDATE"]
    dates.name = "baseline_date"
    return dates


# -----------------------------------------------------------------------------
# Converters' censoring time
# -----------------------------------------------------------------------------


def _check_cohort(cohort: pd.DataFrame) -> pd.DataFrame:
    _require_columns(cohort, _COHORT_COLUMNS, "cohort")
    c = cohort[list(_COHORT_COLUMNS)].copy()
    c["RID"] = c["RID"].astype(int)
    c["baseline_date"] = pd.to_datetime(c["baseline_date"])
    c["event"] = c["event"].astype(int)
    c["time_to_event_days"] = c["time_to_event_days"].astype(int)
    if c["RID"].duplicated().any():
        raise ValueError("cohort has duplicated RIDs.")
    if not c["event"].isin([0, 1]).all():
        raise ValueError("cohort event must be 0 or 1.")
    return c


def _post_baseline_dx_visits(
    adnimerge: pd.DataFrame, cohort: pd.DataFrame
) -> pd.DataFrame:
    """Post-baseline visits with a DX of the cohort RIDs, with ``days``."""
    df = _adnimerge_dates(adnimerge, ["DX", "COLPROT"])
    df = df[df["RID"].isin(cohort["RID"]) & df["DX"].notna()]
    df = df.merge(cohort[["RID", "baseline_date"]], on="RID", how="inner")
    df["days"] = (df["EXAMDATE"] - df["baseline_date"]).dt.days.astype(int)
    df = df[df["days"] > 0]
    return df.sort_values(["RID", "EXAMDATE"], kind="mergesort").reset_index(drop=True)


def phase_end_dates(adnimerge: pd.DataFrame) -> pd.Series:
    """End date of each ADNI phase: latest EXAMDATE recorded under its COLPROT.

    ADNIMERGE does not give the calendar end of a phase, so the latest visit
    of any participant under that protocol stands for it.

    Args:
        adnimerge: ADNIMERGE table with ``RID``, ``EXAMDATE`` and ``COLPROT``.

    Returns:
        Series of ``datetime64`` indexed by ``COLPROT``.
    """
    df = _adnimerge_dates(adnimerge, ["COLPROT"])
    ends = df.groupby("COLPROT")["EXAMDATE"].max()
    ends.name = "phase_end"
    return ends


def converter_followup(
    adnimerge: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    rule: str = "last_visit",
) -> pd.Series:
    """Censoring time C_i in days from baseline, for every cohort patient.

    Converters (``event == 1``) get C_i from ADNIMERGE because
    ``cohort.parquet`` stops their follow-up at the conversion; censored
    patients keep C_i = T_i (their last visit with a DX), under every rule.

    Args:
        adnimerge: ADNIMERGE table with ``RID``, ``EXAMDATE``, ``DX`` and
            ``COLPROT``.
        cohort: Cohort table with ``RID``, ``baseline_date``, ``event`` and
            ``time_to_event_days`` (the cohort builder's output).
        rule: One of :data:`CONVERTER_CENSORING_RULES`:

            * ``"last_visit"``: days to the converter's last post-baseline
              visit with a DX (the conversion visit counts, so C_i ≥ T_i);
            * ``"phase_end"``: days to the end of the ADNI phase of that last
              visit (:func:`phase_end_dates`);
            * ``"data_end"``: days to the latest EXAMDATE of ``adnimerge``.

    Returns:
        Integer series ``censor_days`` indexed by ``RID``, in cohort order.

    Raises:
        ValueError: On an unknown rule, missing columns, or a converter without
            a post-baseline visit with a DX at or after its conversion
            (C_i < T_i), which means the cohort and ADNIMERGE disagree.
    """
    if rule not in CONVERTER_CENSORING_RULES:
        raise ValueError(
            f"Unknown rule {rule!r}; expected one of {CONVERTER_CENSORING_RULES}."
        )
    c = _check_cohort(cohort)
    censor = c.set_index("RID")["time_to_event_days"].astype(np.int64).copy()
    converters = c[c["event"] == 1]
    if converters.empty:
        censor.name = "censor_days"
        return censor

    visits = _post_baseline_dx_visits(adnimerge, converters)
    last = visits.groupby("RID").tail(1).set_index("RID")
    missing = converters["RID"][~converters["RID"].isin(last.index)]
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} converter(s) have no post-baseline visit with a DX "
            "in ADNIMERGE."
        )
    last = last.loc[converters["RID"]]
    base = converters.set_index("RID")["baseline_date"]
    if rule == "last_visit":
        end = last["EXAMDATE"]
    elif rule == "phase_end":
        end = last["COLPROT"].map(phase_end_dates(adnimerge))
    else:
        data_end = pd.to_datetime(adnimerge["EXAMDATE"], errors="raise").max()
        end = pd.Series(data_end, index=last.index)
    days = (end - base).dt.days.astype(np.int64)
    t_event = converters.set_index("RID")["time_to_event_days"]
    if (days < t_event).any():
        raise ValueError(
            f"{int((days < t_event).sum())} converter(s) have C_i < T_i under "
            f"rule {rule!r}: the cohort and ADNIMERGE disagree."
        )
    censor.loc[days.index] = days
    censor.name = "censor_days"
    return censor


def followup_table(adnimerge: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """C_i under every rule, one row per cohort patient (cohort order).

    Args:
        adnimerge: ADNIMERGE table (see :func:`converter_followup`).
        cohort: Cohort table (see :func:`converter_followup`).

    Returns:
        Frame with ``RID``, ``event``, ``time_to_event_days``, one column
        :data:`CENSOR_COLUMNS` per rule (int days) and
        ``n_visits_after_event`` (visits with a DX strictly after T_i; 0 for
        censored patients).
    """
    c = _check_cohort(cohort)
    out = c[["RID", "event", "time_to_event_days"]].reset_index(drop=True)
    for rule in CONVERTER_CENSORING_RULES:
        cens = converter_followup(adnimerge, c, rule=rule)
        out[CENSOR_COLUMNS[rule]] = cens.loc[out["RID"]].to_numpy(dtype=np.int64)
    visits = _post_baseline_dx_visits(adnimerge, c[c["event"] == 1])
    t_event = c.set_index("RID")["time_to_event_days"]
    after = visits[visits["days"] > visits["RID"].map(t_event)]
    n_after = after.groupby("RID").size()
    out["n_visits_after_event"] = (
        out["RID"].map(n_after).fillna(0).astype(np.int64).to_numpy()
    )
    return out


# -----------------------------------------------------------------------------
# Informative censoring: converters' residual follow-up vs reverse Kaplan–Meier
# -----------------------------------------------------------------------------


def reverse_km(
    time: npt.ArrayLike, event: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Reverse Kaplan–Meier of follow-up, Ĝ(t) = P(C > t).

    The end of follow-up of a non-converter is the "event"; a conversion
    censors the follow-up process at T_i. On ties, conversions leave the risk
    set first (scikit-survival's ``reverse=True`` convention).

    Args:
        time: Observed time T_i (days).
        event: Event indicator δ_i (1 = conversion).

    Returns:
        ``(times, g)``: the distinct times and Ĝ just after each of them; Ĝ is
        a right-continuous step function equal to 1 before the first time.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event).astype(bool)
    times, g = kaplan_meier_estimator(e, t, reverse=True)
    return np.asarray(times, dtype=float), np.asarray(g, dtype=float)


def step_at(times: FloatArray, values: FloatArray, t: npt.ArrayLike) -> FloatArray:
    """Right-continuous step function: value at the largest time ≤ t, else 1."""
    tt = np.asarray(t, dtype=float)
    idx = np.searchsorted(times, tt, side="right") - 1
    out = np.where(idx >= 0, values[np.clip(idx, 0, None)], 1.0)
    return np.asarray(out, dtype=float)


def residual_followup(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    censor: npt.ArrayLike,
    ref_time: npt.ArrayLike,
    ref_event: npt.ArrayLike,
    horizons_days: Sequence[float] = (365.0, 730.0, 1095.0),
) -> pd.DataFrame:
    """Converters' follow-up after the event against the non-converters'.

    For each converter i, R_i = C_i − T_i is the follow-up it keeps after
    converting. If converting did not change follow-up, C_i would behave like
    the follow-up of a non-converter still followed at T_i, whose conditional
    law is Ĝ(T_i + s) / Ĝ(T_i), with Ĝ the reverse Kaplan–Meier of the
    reference cohort (:func:`reverse_km`).

    Args:
        time: T_i of the analysed patients (days).
        event: δ_i of the analysed patients; only converters get a row.
        censor: C_i of the analysed patients (days; C_i ≥ T_i).
        ref_time: T_i of the reference cohort for Ĝ.
        ref_event: δ_i of the reference cohort.
        horizons_days: Horizons h for the share still followed beyond T_i + h.

    Returns:
        One row per converter, in input order, with ``time``, ``censor``,
        ``residual`` (C − T), ``g_event`` (Ĝ(T)), ``expected_median`` (the
        smallest s with Ĝ(T + s) ≤ Ĝ(T) / 2; NaN if Ĝ never gets there or
        Ĝ(T) = 0) and, per horizon h, ``obs_gt_<h>`` (1 if R > h) and
        ``exp_gt_<h>`` (Ĝ(T + h) / Ĝ(T); NaN if Ĝ(T) = 0). The frame holds
        participant-level times: keep it in memory and log only
        :func:`summarize_residual_followup`.

    Raises:
        ValueError: If shapes differ or a converter has C_i < T_i.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event).astype(bool)
    c = np.asarray(censor, dtype=float)
    if not (t.shape == e.shape == c.shape):
        raise ValueError("time, event and censor must have the same shape.")
    if (c[e] < t[e]).any():
        raise ValueError("every converter needs C_i >= T_i.")
    g_times, g = reverse_km(ref_time, ref_event)
    tc, cc = t[e], c[e]
    g_event = step_at(g_times, g, tc)
    out = pd.DataFrame(
        {"time": tc, "censor": cc, "residual": cc - tc, "g_event": g_event}
    )
    medians = np.full(tc.shape, np.nan)
    for i, (ti, gi) in enumerate(zip(tc, g_event, strict=True)):
        if gi <= 0.0:
            continue
        hit = (g_times >= ti) & (g <= 0.5 * gi)
        if hit.any():
            medians[i] = float(g_times[hit][0] - ti)
    out["expected_median"] = medians
    for h in horizons_days:
        key = f"{int(h)}"
        out[f"obs_gt_{key}"] = (out["residual"] > h).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                g_event > 0.0, step_at(g_times, g, tc + h) / g_event, np.nan
            )
        out[f"exp_gt_{key}"] = ratio
    return out


def summarize_residual_followup(
    per_converter: pd.DataFrame, horizons_days: Sequence[float]
) -> dict[str, Any]:
    """Aggregates of :func:`residual_followup` (safe to log: no RID, no row).

    Returns:
        Dict with ``n_converters``; ``residual`` quartiles, mean and the count
        with no follow-up after the event (``n_zero``); the quartiles of the
        expected median residual; the sign test (``n_sign``, ``k_below``:
        converters with R_i below their expected median, ``share_below`` and
        its exact two-sided binomial ``p_sign`` against 1/2; without
        informative censoring the share is at most about 1/2); and per
        horizon ``h``: ``n``, ``observed`` and ``expected`` shares still
        followed beyond T + h and ``z`` = (O − E) / sqrt(Σ p(1 − p)).
    """
    r = per_converter["residual"].to_numpy(dtype=float)
    m = per_converter["expected_median"].to_numpy(dtype=float)
    ok = np.isfinite(m)
    k_below = int((r[ok] < m[ok]).sum())
    n_sign = int(ok.sum())
    p_sign = (
        float(stats.binomtest(k_below, n_sign, 0.5).pvalue) if n_sign else float("nan")
    )
    summary: dict[str, Any] = {
        "n_converters": int(r.size),
        "residual": _quartiles(r),
        "n_zero": int((r == 0).sum()),
        "expected_median": _quartiles(m[ok]),
        "n_sign": n_sign,
        "k_below": k_below,
        "share_below": k_below / n_sign if n_sign else float("nan"),
        "p_sign": p_sign,
        "horizons": {},
    }
    for h in horizons_days:
        key = f"{int(h)}"
        p = per_converter[f"exp_gt_{key}"].to_numpy(dtype=float)
        o = per_converter[f"obs_gt_{key}"].to_numpy(dtype=float)
        okh = np.isfinite(p)
        n = int(okh.sum())
        exp_sum = float(p[okh].sum())
        obs_sum = float(o[okh].sum())
        var = float((p[okh] * (1.0 - p[okh])).sum())
        summary["horizons"][key] = {
            "n": n,
            "observed": obs_sum / n if n else float("nan"),
            "expected": exp_sum / n if n else float("nan"),
            "z": (obs_sum - exp_sum) / np.sqrt(var) if var > 0 else float("nan"),
        }
    return summary


def _quartiles(x: FloatArray) -> dict[str, float]:
    if x.size == 0:
        return {k: float("nan") for k in ("q25", "median", "q75", "mean", "min", "max")}
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return {
        "q25": float(q25),
        "median": float(q50),
        "q75": float(q75),
        "mean": float(np.mean(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


# -----------------------------------------------------------------------------
# Decline slopes
# -----------------------------------------------------------------------------


def visits_long(
    adnimerge: pd.DataFrame,
    rids: Iterable[int],
    *,
    measure: str = "cdrsb",
    window_years: float | None = 4.0,
    visit_col: str = "VISCODE",
    baseline_code: str = "bl",
) -> pd.DataFrame:
    """Each patient's own measurements in the window, in long format.

    Args:
        adnimerge: ADNIMERGE table.
        rids: Patients to keep.
        measure: Key of :data:`DECLINE_MEASURES`.
        window_years: Keep 0 ≤ t ≤ ``window_years`` (inclusive); ``None``
            keeps every t ≥ 0 (all visits).
        visit_col: Visit-code column of the baseline row.
        baseline_code: Code of the baseline visit.

    Returns:
        Frame with ``RID``, ``t_years`` (years since that patient's baseline
        EXAMDATE) and ``y``, sorted by ``RID`` and ``t_years``; rows with a
        missing value of the measure are dropped.

    Raises:
        ValueError: On an unknown measure or a RID without a baseline row.
    """
    if measure not in DECLINE_MEASURES:
        raise ValueError(
            f"Unknown measure {measure!r}; expected one of {list(DECLINE_MEASURES)}."
        )
    col = DECLINE_MEASURES[measure]
    rid_list = [int(r) for r in rids]
    base = baseline_exam_dates(
        adnimerge, visit_col=visit_col, baseline_code=baseline_code
    )
    lacking = [r for r in rid_list if r not in base.index]
    if lacking:
        raise ValueError(f"{len(lacking)} RID(s) have no baseline row in ADNIMERGE.")
    df = _adnimerge_dates(adnimerge, [col])
    df = df[df["RID"].isin(rid_list) & df[col].notna()]
    days = (df["EXAMDATE"] - df["RID"].map(base)).dt.days
    long = pd.DataFrame(
        {
            "RID": df["RID"].to_numpy(dtype=np.int64),
            "t_years": days.to_numpy(dtype=float) / DAYS_PER_YEAR,
            "y": df[col].to_numpy(dtype=float),
        }
    )
    keep = long["t_years"] >= 0.0
    if window_years is not None:
        keep &= long["t_years"] <= float(window_years)
    return (
        long[keep]
        .sort_values(["RID", "t_years"], kind="mergesort")
        .reset_index(drop=True)
    )


def ols_slopes(
    long: pd.DataFrame, rids: Iterable[int], *, min_visits: int = 3
) -> pd.DataFrame:
    """Per-patient least-squares line y = a + b t on that patient's rows only.

    Args:
        long: Output of :func:`visits_long` (``RID``, ``t_years``, ``y``).
        rids: Patients to report, in output order (a patient without rows gets
            ``n_visits = 0``).
        min_visits: Minimum number of measurements for a valid slope.

    Returns:
        Frame indexed by ``RID`` with ``slope`` (units per year),
        ``intercept``, ``n_visits``, ``span_years`` (last − first t) and
        ``valid`` (``n_visits >= min_visits`` and ``span_years > 0``); slope
        and intercept are NaN when not valid.
    """
    rid_list = [int(r) for r in rids]
    groups = {int(k): g for k, g in long.groupby("RID", sort=False)}
    rows: list[dict[str, Any]] = []
    for rid in rid_list:
        g = groups.get(rid)
        n = 0 if g is None else len(g)
        t = np.empty(0) if g is None else g["t_years"].to_numpy(dtype=float)
        y = np.empty(0) if g is None else g["y"].to_numpy(dtype=float)
        span = float(np.ptp(t)) if n else 0.0
        valid = n >= min_visits and span > 0.0
        slope = intercept = float("nan")
        if valid:
            tc = t - t.mean()
            slope = float(np.dot(tc, y - y.mean()) / np.dot(tc, tc))
            intercept = float(y.mean() - slope * t.mean())
        rows.append(
            {
                "RID": rid,
                "slope": slope,
                "intercept": intercept,
                "n_visits": n,
                "span_years": span,
                "valid": valid,
            }
        )
    return pd.DataFrame(rows).set_index("RID")


def decline_slopes(
    adnimerge: pd.DataFrame,
    rids: Iterable[int],
    *,
    measure: str = "cdrsb",
    window_years: float | None = 4.0,
    min_visits: int = 3,
) -> pd.DataFrame:
    """Per-patient slope of a decline measure (see :func:`ols_slopes`).

    Args:
        adnimerge: ADNIMERGE table.
        rids: Patients.
        measure: Key of :data:`DECLINE_MEASURES`.
        window_years: Window of :func:`visits_long` (``None`` = all visits).
        min_visits: Minimum number of measurements in the window.

    Returns:
        The :func:`ols_slopes` frame, indexed by ``RID`` in ``rids`` order.
    """
    rid_list = [int(r) for r in rids]
    long = visits_long(adnimerge, rid_list, measure=measure, window_years=window_years)
    return ols_slopes(long, rid_list, min_visits=min_visits)


def cdrsb_slopes(
    adnimerge: pd.DataFrame,
    rids: Iterable[int],
    window_years: float = 4,
    min_visits: int = 3,
) -> pd.DataFrame:
    """CDR-SB slope in points per year (ADR-0017 item 6).

    Least squares on each patient's own visits with 0 ≤ t ≤ ``window_years``
    years since baseline, valid with at least ``min_visits`` of them.

    Returns:
        Frame indexed by ``RID`` with ``slope``, ``intercept``, ``n_visits``,
        ``span_years`` and ``valid``.
    """
    return decline_slopes(
        adnimerge,
        rids,
        measure="cdrsb",
        window_years=float(window_years),
        min_visits=min_visits,
    )


def select_slopes(
    slopes: pd.DataFrame,
    *,
    measure: str = "cdrsb",
    window_years: float = 4.0,
    main_only: bool = True,
) -> pd.Series:
    """Valid slopes of one variant from ``decline_slopes.parquet``.

    The default is the primary outcome of OE4: CDR-SB, 4-year window, main
    cohort (336 patients in the 27 April 2026 snapshot).

    Args:
        slopes: The long table written by ``scripts/04c_build_outcomes.py``
            (``RID``, ``measure``, ``window_years``, ``slope``, ``valid``,
            ``in_main_cohort``, …).
        measure: Key of :data:`DECLINE_MEASURES`.
        window_years: 4.0 or ``inf`` (all visits).
        main_only: Keep only the 339-patient cohort.

    Returns:
        Slope per patient, indexed by ``RID``.
    """
    keep = (
        (slopes["measure"] == measure)
        & (slopes["window_years"] == float(window_years))
        & slopes["valid"].astype(bool)
    )
    if main_only:
        keep &= slopes["in_main_cohort"].astype(bool)
    out = slopes.loc[keep].set_index("RID")["slope"].astype(float)
    return out


# -----------------------------------------------------------------------------
# Mixed-model slopes (exploratory)
# -----------------------------------------------------------------------------


def _blup(
    t: FloatArray,
    y: FloatArray,
    beta: FloatArray,
    cov_re: FloatArray,
    scale: float,
) -> FloatArray:
    """Best linear unbiased predictor of one patient's (intercept, slope) effect.

    b̂ = G Zᵀ (Z G Zᵀ + σ² I)⁻¹ (y − Z β), with Z = [1, t].
    """
    z = np.column_stack([np.ones_like(t), t])
    v = z @ cov_re @ z.T + scale * np.eye(t.size)
    resid = y - z @ beta
    return np.asarray(cov_re @ z.T @ np.linalg.solve(v, resid), dtype=float)


def fit_mixed_slopes(train_long: pd.DataFrame, test_long: pd.DataFrame) -> pd.DataFrame:
    """Shrunken slopes from a random-intercept, random-slope model (exploratory).

    ``y = (β₀ + b₀ᵢ) + (β₁ + b₁ᵢ) t + ε`` is fitted by REML with statsmodels
    ``MixedLM`` on the train patients only. Every patient's slope is then
    β̂₁ + b̂₁ᵢ, with b̂ᵢ the BLUP from that patient's own visits and the train
    estimates (β̂, Ĝ, σ̂²): test patients contribute their visits, but no
    parameter (a sensitivity of the decline outcome).

    Args:
        train_long: Long table (``RID``, ``t_years``, ``y``) of train patients.
        test_long: Same for test patients (RIDs disjoint from train).

    Returns:
        Frame with ``RID``, ``split`` (``"train"``/``"test"``), ``intercept``
        and ``slope``, train first. ``attrs`` holds ``fe_intercept``,
        ``fe_slope``, ``cov_re`` (2 × 2 list), ``scale`` and ``converged``.

    Raises:
        ValueError: If train and test share a RID or train is empty.
    """
    for name, df in (("train_long", train_long), ("test_long", test_long)):
        _require_columns(df, ["RID", "t_years", "y"], name)
    train_rids = set(train_long["RID"].astype(int))
    test_rids = set(test_long["RID"].astype(int))
    if not train_rids:
        raise ValueError("train_long is empty.")
    if train_rids & test_rids:
        raise ValueError(
            f"{len(train_rids & test_rids)} RID(s) are in both train and test."
        )
    data = train_long.reset_index(drop=True)
    exog = np.column_stack([np.ones(len(data)), data["t_years"].to_numpy(float)])
    model = MixedLM(
        data["y"].to_numpy(float),
        exog,
        groups=data["RID"].to_numpy(),
        exog_re=exog.copy(),
    )
    result = model.fit(reml=True)
    beta = np.asarray(result.fe_params, dtype=float)
    cov_re = np.asarray(result.cov_re, dtype=float)
    scale = float(result.scale)

    rows: list[dict[str, Any]] = []
    for split, long in (("train", train_long), ("test", test_long)):
        for rid, g in long.groupby("RID", sort=True):
            b = _blup(
                g["t_years"].to_numpy(float),
                g["y"].to_numpy(float),
                beta,
                cov_re,
                scale,
            )
            rows.append(
                {
                    "RID": int(rid),
                    "split": split,
                    "intercept": float(beta[0] + b[0]),
                    "slope": float(beta[1] + b[1]),
                }
            )
    out = pd.DataFrame(rows, columns=["RID", "split", "intercept", "slope"])
    out.attrs.update(
        {
            "fe_intercept": float(beta[0]),
            "fe_slope": float(beta[1]),
            "cov_re": cov_re.tolist(),
            "scale": scale,
            "converged": bool(result.converged),
        }
    )
    return out


def extended_mci_rids(
    adnimerge: pd.DataFrame,
    somascan_rids: Iterable[int],
    allowed_dx: Iterable[str],
) -> list[int]:
    """RIDs with a CSF SomaScan sample (any visit) and baseline DX_bl in ``allowed_dx``.

    The extended decline cohort, exploratory (417 MCI
    patients in the 27 April 2026 snapshot; 403 of them have the sample at
    baseline).

    Args:
        adnimerge: ADNIMERGE table with ``RID`` and ``DX_bl``.
        somascan_rids: RIDs present in the SomaScan matrix.
        allowed_dx: Baseline diagnoses kept (``EMCI``, ``LMCI``).

    Returns:
        Sorted list of RIDs.
    """
    _require_columns(adnimerge, ["RID", "DX_bl"], "ADNIMERGE")
    dx = adnimerge[["RID", "DX_bl"]].dropna().copy()
    dx["RID"] = dx["RID"].astype(int)
    first = dx.drop_duplicates("RID").set_index("RID")["DX_bl"]
    allowed = set(allowed_dx)
    ss = {int(r) for r in somascan_rids}
    return sorted(int(r) for r, d in first.items() if r in ss and d in allowed)
