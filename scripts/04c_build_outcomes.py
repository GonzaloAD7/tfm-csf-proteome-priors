"""Entry point: outcomes from ADNIMERGE (pre-G0, no proteome).

Reads the composition config ``configs/build_outcomes.yaml`` (base + ADNI
data) and builds the two outcomes that need ADNIMERGE beyond
``cohort.parquet``, with :mod:`tfm.data.outcomes`:

* ``data/interim/converter_followup.parquet``: one row per cohort patient
  (339) with ``event``, ``time_to_event_days`` (T_i), the censoring time C_i
  under each rule (``c_last_visit_days``, ``c_phase_end_days``,
  ``c_data_end_days``; censored patients C_i = T_i) and
  ``n_visits_after_event``. Needed by the interval formulation of TabPFN
  (ADR-0023 item 7), because the cohort stops a converter's follow-up at the
  conversion.
* ``data/interim/decline_slopes.parquet``: long table (RID × measure ×
  window) of per-patient least-squares slopes for the 417 MCI patients with
  CSF SomaScan: CDR-SB (primary), ADAS13 and hippocampal volume, over 4 years
  and over all visits, with ``in_main_cohort`` and ``somascan_at_baseline``.
  The primary OE4 outcome is ``tfm.data.outcomes.select_slopes`` (CDR-SB,
  4 years, main cohort).
* ``reports/logs/outcomes.txt``: checks of the ADNIMERGE columns, the C_i
  distributions, the informative-censoring comparison (converters' follow-up
  after converting vs the reverse Kaplan–Meier of the non-converters, against
  the 403 and the 339 cohorts), the slope distributions with their checks,
  and the exploratory mixed-model check on the outer folds of repetition 1.

Inputs read: ADNIMERGE, the ``RID`` and ``VISCODE2`` columns of the SomaScan
matrix (to know who has a CSF sample), ``cohort.parquet`` and the split files
(only for the mixed-model check). No proteome value is read and no model uses
proteomic inputs. Logs hold aggregates only.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from tfm.data.adni import build_cohort_from_tables
from tfm.data.fold_pipeline import file_sha256
from tfm.data.outcomes import (
    CENSOR_COLUMNS,
    DAYS_PER_YEAR,
    DECLINE_MEASURES,
    baseline_exam_dates,
    decline_slopes,
    extended_mci_rids,
    fit_mixed_slopes,
    followup_table,
    ols_slopes,
    phase_end_dates,
    residual_followup,
    select_slopes,
    summarize_residual_followup,
    visits_long,
)
from tfm.data.repeated_splits import load_repeated_splits
from tfm.utils.io import ensure_dir, save_parquet
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

# ADNIMERGE columns this task relies on; checked before anything is computed.
_ADNIMERGE_COLUMNS: tuple[str, ...] = (
    "RID",
    "VISCODE",
    "EXAMDATE",
    "Years_bl",
    "DX",
    "DX_bl",
    "COLPROT",
    *DECLINE_MEASURES.values(),
)
# Largest |Years_bl − days / 365.25| accepted (ADNIMERGE rounds Years_bl).
_YEARS_BL_TOL: float = 1e-3


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def check_adnimerge(adnimerge: pd.DataFrame, visit_col: str) -> list[str]:
    """Check the columns this task uses and describe them (aggregates only).

    Raises:
        ValueError: If a column is missing, a baseline row is duplicated, or
            ``Years_bl`` disagrees with the EXAMDATE arithmetic.
    """
    missing = [c for c in _ADNIMERGE_COLUMNS if c not in adnimerge.columns]
    if missing:
        raise ValueError(f"ADNIMERGE lacks the columns {missing}.")
    dates = pd.to_datetime(adnimerge["EXAMDATE"], errors="raise")
    base = baseline_exam_dates(adnimerge, visit_col=visit_col)
    n_bl_rows = int((adnimerge[visit_col] == "bl").sum())
    if n_bl_rows != len(base):
        raise ValueError(f"{n_bl_rows - len(base)} duplicated baseline rows.")
    rid = adnimerge["RID"].astype(int)
    days = (dates - rid.map(base)).dt.days
    has_base = days.notna()
    diff = np.abs(adnimerge.loc[has_base, "Years_bl"] - days[has_base] / DAYS_PER_YEAR)
    max_diff = float(diff.max())
    if max_diff > _YEARS_BL_TOL:
        raise ValueError(f"Years_bl differs from days/365.25 by up to {max_diff:.4g}.")
    phases = phase_end_dates(adnimerge)
    lines = [
        f"ADNIMERGE rows / RIDs        : {len(adnimerge)} / {rid.nunique()}",
        f"Columns used (all present)   : {', '.join(_ADNIMERGE_COLUMNS)}",
        f"EXAMDATE range               : {dates.min().date()} to {dates.max().date()}",
        f"Rows before their baseline   : {int((days < 0).sum())}",
        f"max |Years_bl - days/365.25| : {max_diff:.2e} years "
        "(time axis = days / 365.25 from the baseline EXAMDATE)",
        "Phase ends (latest EXAMDATE per COLPROT): "
        + ", ".join(f"{k} {v.date()}" for k, v in phases.items()),
        "Rows with a missing DX       : "
        f"{int(adnimerge['DX'].isna().sum())} of {len(adnimerge)}",
    ]
    return lines


def read_somascan_rids(cfg: DictConfig) -> pd.DataFrame:
    """RID and visit code of every SomaScan sample (no aptamer column read)."""
    visit = str(cfg.data.cohort.somascan_visit_col)
    meta = pd.read_csv(
        Path(str(cfg.data.files.somascan_matrix)),
        usecols=["RID", visit],
        low_memory=False,
    )
    meta["RID"] = meta["RID"].astype(int)
    return meta.rename(columns={visit: "visit"})


def rebuild_n403(
    adnimerge: pd.DataFrame, somascan: pd.DataFrame, cfg: DictConfig, main: pd.DataFrame
) -> pd.DataFrame:
    """The ADR-0019 cohort without the follow-up filter, in memory only.

    Raises:
        ValueError: If the main cohort is not contained in it with identical
            event and time.
    """
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    assert isinstance(data_cfg, dict)
    data_cfg["cohort"]["min_censored_followup_days"] = 0
    bl_rids = set(
        somascan.loc[
            somascan["visit"] == str(cfg.data.cohort.baseline_visit_code), "RID"
        ]
    )
    n403 = build_cohort_from_tables(adnimerge, bl_rids, OmegaConf.create(data_cfg))
    merged = main[["RID", "event", "time_to_event_days"]].merge(
        n403[["RID", "event", "time_to_event_days"]],
        on="RID",
        how="left",
        suffixes=("", "_403"),
    )
    same = bool(
        merged["event_403"].notna().all()
        and (merged["event"] == merged["event_403"]).all()
        and (merged["time_to_event_days"] == merged["time_to_event_days_403"]).all()
    )
    if not same:
        raise ValueError("the main cohort is not a subset of the rebuilt 403 cohort.")
    return n403


# -----------------------------------------------------------------------------
# Converter follow-up
# -----------------------------------------------------------------------------


def _fmt_q(q: dict[str, float], unit: str = "", digits: int = 0) -> str:
    f = f"{{:.{digits}f}}"
    return (
        f"median {f.format(q['median'])}{unit} "
        f"(IQR {f.format(q['q25'])}–{f.format(q['q75'])}; "
        f"range {f.format(q['min'])}–{f.format(q['max'])}; "
        f"mean {f.format(q['mean'])})"
    )


def _quart(x: np.ndarray) -> dict[str, float]:
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return {
        "q25": float(q25),
        "median": float(q50),
        "q75": float(q75),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
    }


def followup_lines(
    table: pd.DataFrame, adnimerge: pd.DataFrame, cohort: pd.DataFrame
) -> list[str]:
    """C_i checks and distributions (aggregates only).

    Raises:
        ValueError: If a converter has C_i < T_i or a censored patient has
            C_i ≠ T_i under some rule.
    """
    conv = table[table["event"] == 1]
    cens = table[table["event"] == 0]
    t_conv = conv["time_to_event_days"].to_numpy()
    for rule, col in CENSOR_COLUMNS.items():
        if (conv[col].to_numpy() < t_conv).any():
            raise ValueError(f"C_i < T_i for a converter under rule {rule}.")
        if (cens[col] != cens["time_to_event_days"]).any():
            raise ValueError(f"C_i != T_i for a censored patient under rule {rule}.")

    resid = conv["c_last_visit_days"].to_numpy() - t_conv
    n_after = conv["n_visits_after_event"].to_numpy()
    # Literal reading of "last ADNIMERGE visit": any row, with or without DX.
    am = adnimerge[["RID", "EXAMDATE"]].copy()
    am["RID"] = am["RID"].astype(int)
    am["EXAMDATE"] = pd.to_datetime(am["EXAMDATE"])
    base = cohort.set_index("RID")["baseline_date"]
    am = am[am["RID"].isin(conv["RID"])]
    am_days = (am["EXAMDATE"] - am["RID"].map(pd.to_datetime(base))).dt.days
    last_any = am_days.groupby(am["RID"]).max().loc[conv["RID"]].to_numpy()
    resid_any = last_any - t_conv
    lines = [
        f"Cohort: {len(table)} patients, {len(conv)} converters, "
        f"{len(cens)} censored (C_i = T_i under every rule: checked).",
        f"C_i >= T_i for all {len(conv)} converters under every rule: checked.",
        "",
        "Rule last_visit (last post-baseline visit with a DX):",
        "  C_i - T_i (days): " + _fmt_q(_quart(resid)),
        f"  converters without a visit after the conversion (C_i = T_i): "
        f"{int((resid == 0).sum())} of {len(conv)}",
        "  visits with a DX after the conversion: "
        + ", ".join(f"{k}: {int((n_after == k).sum())}" for k in range(0, 4))
        + f", >=4: {int((n_after >= 4).sum())}",
        "  Variant with any ADNIMERGE row (with or without DX): C_i - T_i "
        + _fmt_q(_quart(resid_any))
        + f"; {int((resid_any > resid).sum())} converters have later rows without "
        f"a DX; {int((resid_any == 0).sum())} have no later row at all.",
    ]
    for rule in ("phase_end", "data_end"):
        r = conv[CENSOR_COLUMNS[rule]].to_numpy() - t_conv
        lines.append(f"Rule {rule}: C_i - T_i (days): " + _fmt_q(_quart(r)))
    return lines


def boundary_lines(table: pd.DataFrame, n_intervals: int) -> list[str]:
    """How many rows each rule would drop at pooled event-time quantiles.

    Indicative only: the real boundaries are quantiles of each train fold.
    """
    conv = table[table["event"] == 1]
    cens = table[table["event"] == 0]
    probs = np.arange(1, n_intervals) / n_intervals
    bounds = np.quantile(conv["time_to_event_days"].to_numpy(dtype=float), probs)
    lines = [
        f"Boundaries t_k at the {', '.join(f'{p:.0%}' for p in probs)} quantiles "
        "of all 170 event times (indicative; the runs use train-fold quantiles): "
        + ", ".join(f"{b:.0f}" for b in bounds)
        + " days.",
        "A row (patient i, boundary k) exists only if t_k < C_i. Converters "
        "without a row at t_k under each rule (censored patients in brackets, "
        "same under every rule):",
    ]
    n_cens = [int((cens["time_to_event_days"].to_numpy() <= b).sum()) for b in bounds]
    for rule, col in CENSOR_COLUMNS.items():
        c = conv[col].to_numpy()
        counts = [int((c <= b).sum()) for b in bounds]
        lines.append(
            f"  {rule:<10}: "
            + ", ".join(
                f"t_{k + 1} {n} [{m}]"
                for k, (n, m) in enumerate(zip(counts, n_cens, strict=True))
            )
        )
    return lines


def censoring_lines(
    table: pd.DataFrame, refs: dict[str, pd.DataFrame], horizons: list[float]
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Converters' residual follow-up vs reverse Kaplan–Meier (aggregates)."""
    lines = [
        "Is the converters' censoring informative?",
        "Converters keep R_i = C_i - T_i days of follow-up after converting "
        "(rule last_visit). If converting did not change follow-up, C_i would "
        "follow the reverse Kaplan-Meier G of the reference cohort conditioned "
        "on C > T_i: expected median residual m_i, and P(R_i > h) = "
        "G(T_i + h) / G(T_i).",
    ]
    summaries: dict[str, dict[str, Any]] = {}
    conv_mask = table["event"].to_numpy() == 1
    for name, ref in refs.items():
        per = residual_followup(
            table["time_to_event_days"],
            table["event"],
            table["c_last_visit_days"],
            ref["time_to_event_days"],
            ref["event"],
            horizons_days=horizons,
        )
        assert len(per) == int(conv_mask.sum())
        s = summarize_residual_followup(per, horizons)
        summaries[name] = s
        n_ref_cens = int((ref["event"] == 0).sum())
        lines += [
            "",
            f"Reference {name}: {len(ref)} patients ({n_ref_cens} non-converters).",
            "  Observed R_i (days): " + _fmt_q(s["residual"]),
            "  Expected median residual m_i (days): " + _fmt_q(s["expected_median"]),
            f"  Sign test: {s['k_below']} of {s['n_sign']} converters "
            f"({s['share_below']:.1%}) have R_i < m_i (at most ~50% expected "
            f"without informative censoring); exact binomial p = "
            f"{s['p_sign']:.2g}.",
        ]
        for h, hs in s["horizons"].items():
            lines.append(
                f"  Still followed > {h} days after converting: observed "
                f"{hs['observed']:.1%} vs expected {hs['expected']:.1%} "
                f"(n = {hs['n']}, z = {hs['z']:.2f})."
            )
    return lines, summaries


# -----------------------------------------------------------------------------
# Decline
# -----------------------------------------------------------------------------


def build_slopes(
    adnimerge: pd.DataFrame,
    rids: list[int],
    main_rids: set[int],
    baseline_rids: set[int],
    measures: list[str],
    window_years: float,
    min_visits: int,
) -> pd.DataFrame:
    """Long table RID × measure × window (4 years and all visits)."""
    frames = []
    for measure, window in product(measures, (window_years, None)):
        s = decline_slopes(
            adnimerge,
            rids,
            measure=measure,
            window_years=window,
            min_visits=min_visits,
        ).reset_index()
        s.insert(1, "measure", measure)
        s.insert(2, "window_years", float("inf") if window is None else window)
        frames.append(s)
    out = pd.concat(frames, ignore_index=True)
    out["in_main_cohort"] = out["RID"].isin(main_rids)
    out["somascan_at_baseline"] = out["RID"].isin(baseline_rids)
    out["n_visits"] = out["n_visits"].astype(np.int64)
    out["valid"] = out["valid"].astype(bool)
    return out


def slope_lines(
    slopes: pd.DataFrame, targets: DictConfig, primary: str, window_years: float
) -> list[str]:
    """Slope distributions per variant and the comparison with expected counts."""

    def describe(sel: pd.DataFrame) -> str:
        v = sel.loc[sel["valid"], "slope"].to_numpy(dtype=float)
        if v.size == 0:
            return "no valid slope"
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        return (
            f"{v.size} of {len(sel)} valid; median {q50:.3f}/year "
            f"(IQR {q25:.3f} to {q75:.3f})"
        )

    lines = []
    for (measure, window), sel in slopes.groupby(["measure", "window_years"]):
        wlabel = "all visits" if np.isinf(window) else f"{window:g} years"
        main = sel[sel["in_main_cohort"]]
        lines.append(
            f"{measure:<12} {wlabel:<10} main: {describe(main)}; "
            f"extended: {describe(sel)}"
        )
    prim = slopes[
        (slopes["measure"] == primary) & (slopes["window_years"] == window_years)
    ]
    main = prim[prim["in_main_cohort"]]
    v = main.loc[main["valid"], "slope"].to_numpy(dtype=float)
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    invalid = main[~main["valid"]]
    n_ext_valid = int(prim["valid"].sum())

    def mark(ok: bool) -> str:
        return "MATCH" if ok else "DIFF"

    lines += [
        "",
        "Checks against the expected cohort counts:",
        f"  main cohort size            : {len(main)} (expected {targets.n_main}) "
        f"{mark(len(main) == int(targets.n_main))}",
        f"  valid slopes (main)         : {v.size} (expected {targets.n_main_valid}) "
        f"{mark(v.size == int(targets.n_main_valid))}",
        f"  median slope                : {q50:.3f} (expected {targets.median_slope}) "
        f"{mark(round(q50, 2) == float(targets.median_slope))}",
        f"  IQR                         : {q25:.3f} to {q75:.3f} (expected "
        f"{targets.iqr_slope[0]} to {targets.iqr_slope[1]}) "
        f"{mark(round(q25, 2) == float(targets.iqr_slope[0]) and round(q75, 2) == float(targets.iqr_slope[1]))}",  # noqa: E501
        f"  extended cohort size        : {len(prim)} (expected {targets.n_extended}) "
        f"{mark(len(prim) == int(targets.n_extended))}",
        f"  valid slopes (extended)     : {n_ext_valid} (expected "
        f"{targets.n_extended_valid}) "
        f"{mark(n_ext_valid == int(targets.n_extended_valid))}",
        "  main-cohort patients without a valid slope, by number of CDR-SB "
        "measurements in the window: "
        + ", ".join(
            f"{k}: {int((invalid['n_visits'] == k).sum())}"
            for k in sorted(invalid["n_visits"].unique())
        ),
        f"  extended patients with the SomaScan sample after baseline: "
        f"{int((~prim['somascan_at_baseline']).sum())} of {len(prim)}",
        "  CDR-SB measurements per valid slope (main): "
        + _fmt_q(_quart(main.loc[main["valid"], "n_visits"].to_numpy(float)), "", 1)
        + "; span (years): "
        + _fmt_q(_quart(main.loc[main["valid"], "span_years"].to_numpy(float)), "", 2),
    ]
    return lines


def mixed_lines(
    adnimerge: pd.DataFrame,
    slopes: pd.DataFrame,
    cfg: DictConfig,
    window_years: float,
) -> list[str]:
    """Exploratory mixed-model slopes on the outer folds of one repetition."""
    rep = int(cfg.outcomes.mixed.rep)
    ols = select_slopes(slopes, measure="cdrsb", window_years=window_years)
    long = visits_long(adnimerge, ols.index, measure="cdrsb", window_years=window_years)
    splits = load_repeated_splits(cfg)[rep]
    lines = [
        f"Mixed model (random intercept and slope, REML), CDR-SB over "
        f"{window_years:g} years, decline cohort ({len(ols)}), fitted on each "
        f"outer train fold of repetition {rep}; test patients get BLUPs from "
        "their own visits and the train estimates (exploratory)."
    ]
    for fold in splits:
        tr = set(int(r) for r in fold["train_rids"])
        te = set(int(r) for r in fold["test_rids"])
        fit = fit_mixed_slopes(long[long["RID"].isin(tr)], long[long["RID"].isin(te)])
        test = fit[fit["split"] == "test"].set_index("RID")["slope"]
        ols_test = ols.loc[test.index]
        r = float(np.corrcoef(test.to_numpy(), ols_test.to_numpy())[0, 1])
        lines.append(
            f"  outer {fold['outer_fold']}: converged {fit.attrs['converged']}; "
            f"fixed slope {fit.attrs['fe_slope']:.3f}/year; slope sd "
            f"{np.sqrt(fit.attrs['cov_re'][1][1]):.3f}; test n = {len(test)}, "
            f"median {test.median():.3f} vs OLS {ols_test.median():.3f}, "
            f"r = {r:.3f}"
        )
    return lines


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def run(cfg: DictConfig) -> dict[str, Any]:
    """Build the outcomes, write the two parquets and the log.

    Returns:
        Dict with the follow-up table, the slopes table and the
        informative-censoring summaries.
    """
    set_all_seeds(int(cfg.seed))
    oc = cfg.outcomes
    outputs = cfg.data.outputs
    adnimerge_path = Path(str(cfg.data.files.adnimerge))
    logger.info("Loading ADNIMERGE from %s", adnimerge_path)
    adnimerge = pd.read_csv(adnimerge_path, low_memory=False)
    visit_col = str(cfg.data.cohort.adnimerge_visit_col)
    check = check_adnimerge(adnimerge, visit_col)

    cohort = pd.read_parquet(Path(str(outputs.cohort_parquet)))
    cohort["RID"] = cohort["RID"].astype(int)
    somascan = read_somascan_rids(cfg)
    n403 = rebuild_n403(adnimerge, somascan, cfg, cohort)

    # Converters' censoring time.
    table = followup_table(adnimerge, cohort)
    fu_lines = followup_lines(table, adnimerge, cohort)
    b_lines = boundary_lines(table, int(oc.followup.n_intervals))
    refs = {"n403": n403, "n339": cohort}
    refs = {k: refs[k] for k in oc.followup.references}
    horizons = [float(h) for h in oc.followup.horizons_days]
    c_lines, summaries = censoring_lines(table, refs, horizons)

    # Decline slopes.
    dc = oc.decline
    window = float(dc.window_years)
    ext = extended_mci_rids(
        adnimerge, somascan["RID"], list(cfg.data.cohort.baseline_dx_allowed)
    )
    bl_code = str(cfg.data.cohort.baseline_visit_code)
    bl_rids = set(somascan.loc[somascan["visit"] == bl_code, "RID"])
    main_rids = set(cohort["RID"])
    if not main_rids <= set(ext):
        raise ValueError("the main cohort is not inside the extended MCI set.")
    slopes = build_slopes(
        adnimerge,
        ext,
        main_rids,
        bl_rids,
        [str(m) for m in dc.measures],
        window,
        int(dc.min_visits),
    )
    s_lines = slope_lines(slopes, oc.targets, str(dc.primary_measure), window)
    # Cross-check of the primary slope with the documented wrapper.
    prim = select_slopes(slopes, measure=str(dc.primary_measure), window_years=window)
    again = ols_slopes(
        visits_long(adnimerge, prim.index, window_years=window),
        prim.index,
        min_visits=int(dc.min_visits),
    )["slope"]
    if not np.allclose(prim.to_numpy(), again.loc[prim.index].to_numpy()):
        raise ValueError("primary slopes differ between two computations.")
    m_lines = mixed_lines(adnimerge, slopes, cfg, window)

    fu_path = save_parquet(table, Path(str(outputs.converter_followup_parquet)))
    sl_path = save_parquet(slopes, Path(str(outputs.decline_slopes_parquet)))
    log_path = Path(str(oc.log))
    ensure_dir(log_path.parent)
    header = [
        "Outcomes: converter follow-up and decline slopes (pre-G0)",
        "=" * 72,
        f"Run (UTC)          : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD)     : {_resolve_git_sha()}",
        f"ADNIMERGE          : {adnimerge_path.name} "
        f"(sha256 {file_sha256(adnimerge_path)[:16]}…)",
        f"Outputs            : {fu_path.name} ({len(table)} rows), "
        f"{sl_path.name} ({len(slopes)} rows)",
        "No proteome value read; aggregates only.",
    ]
    blocks = [
        header,
        ["", "ADNIMERGE checks", "-" * 16, *check],
        [
            "",
            "Converters' censoring time C_i",
            "-" * 30,
            f"403 cohort rebuilt in memory (min_censored_followup_days=0): "
            f"{len(n403)} patients, {int(n403['event'].sum())} converters; "
            "it contains the 339 with identical event and time (checked).",
            *fu_lines,
            "",
            *b_lines,
        ],
        ["", *c_lines],
        ["", "Decline slopes", "-" * 14, *s_lines],
        ["", *m_lines],
    ]
    log_path.write_text(
        "\n".join(line for block in blocks for line in block) + "\n", encoding="utf-8"
    )
    logger.info("Wrote %s, %s and %s.", fu_path, sl_path, log_path)
    return {"followup": table, "slopes": slopes, "censoring": summaries}


@hydra.main(version_base=None, config_path="../configs", config_name="build_outcomes")
def main(cfg: DictConfig) -> None:
    """Hydra entry point."""
    run(cfg)


if __name__ == "__main__":
    main()
