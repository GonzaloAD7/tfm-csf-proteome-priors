"""Entry point: extract baseline clinical covariates and persist artifacts.

Reads the composition config ``configs/extract_covariates.yaml`` (base + ADNI
data), delegates the extraction logic to :mod:`tfm.data.adni`, and writes:

* ``data/interim/covariates_baseline.parquet`` — canonical 14-column table
  (``RID``, 12 covariates, ``abeta42_saturated_high``), one row per cohort
  RID, sorted by ``RID``; Aβ42 parsed per
  ``covariates.abeta42_upper_saturation`` (``clip``, ADR-0018).
* ``data/interim/covariates_baseline_adr0010.parquet`` — the same table with
  Aβ42 ``>1700`` parsed as NaN (ADR-0010), for the exploratory ADR-0010
  sensitivity. Only ``abeta42`` differs, on the flagged rows.
* ``reports/tables/missingness.csv``           — per-variable missingness
  of the main table, stratified by event class (ADR-0003).
* ``reports/logs/covariates_extraction.txt``    — descriptive audit log
  (Elecsys ``<``/``>`` counts, Aβ42 clipping counts, missingness summary,
  deviations from the expected percentages). Counts only, no
  participant-level values.

Methodology notes:

* CSF Aβ42 / tTau / pTau181 come from the Roche Elecsys immunoassay columns
  in ADNIMERGE (``ABETA``, ``TAU``, ``PTAU``), per ADR-0003. SomaScan-derived
  equivalents are deliberately *not* pulled here.
* RAVLT covers several subscales in ADNIMERGE; we use ``RAVLT_immediate``
  (immediate-recall sum across trials 1–5) because it is the most
  consistently populated and the most cited single RAVLT predictor of
  MCI→AD conversion.
* Assay-saturated strings follow ADR-0010 (NaN), except Aβ42 ``>1700``,
  clipped to 1700.0 per ADR-0018. Total tau and pTau181 keep
  ADR-0010 in both tables.
* No imputation, normalization, scaling, or feature selection is applied.
  Those steps run inside outer training folds in later stages.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.adni import (
    ABETA42_SATURATED_HIGH_COLUMN,
    extract_covariates_from_tables,
    make_missingness_report,
)
from tfm.utils.io import ensure_dir, save_parquet
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


# Expected missingness percentages (ADR-0003). Deviations
# above this tolerance are flagged in the audit log for investigation. Aβ42
# depends on the parser mode: about 14% under ADR-0010 (the ">1700" values
# become NaN), 0% under ADR-0018 (they are clipped; the 27Apr2026 snapshot
# has no "<X" Aβ42 and no source NaN for the cohort).
_EXPECTED_MISSINGNESS_PCT: dict[str, float] = {
    "ptau181": 0.0,
    "ttau": 0.0,
    "adas13": 1.0,
}
_EXPECTED_ABETA42_MISSINGNESS_PCT: dict[str, float] = {"nan": 14.0, "clip": 0.0}
_DEVIATION_TOLERANCE_PCT: float = 5.0
_HIGH_MISSINGNESS_FLAG_PCT: float = 30.0

# Aβ42 mode of the ADR-0010 sensitivity table.
_ADR0010_MODE: str = "nan"


def _expected_missingness(abeta42_mode: str) -> dict[str, float]:
    """Expected missingness per variable for the given Aβ42 parser mode."""
    return {
        **_EXPECTED_MISSINGNESS_PCT,
        "abeta42": _EXPECTED_ABETA42_MISSINGNESS_PCT[abeta42_mode],
    }


def check_abeta42_variants(
    main: pd.DataFrame, adr0010: pd.DataFrame
) -> dict[str, object]:
    """Check that the ADR-0018 and ADR-0010 tables differ only where expected.

    Both tables come from the same ADNIMERGE rows. They must be identical in
    every column but ``abeta42``; ``abeta42`` must be identical outside the
    rows flagged by ``abeta42_saturated_high``; on those rows the ADR-0010
    table holds NaN and, in clip mode, the main table a finite bound.

    Args:
        main: Table parsed with the configured Aβ42 mode.
        adr0010: Table parsed with ``abeta42_upper_saturation="nan"``.

    Returns:
        Aggregate counts for the log: ``n_flagged``, ``clip_values`` (sorted
        distinct values on the flagged rows of ``main``), ``n_at_clip_value``
        (rows of ``main`` whose Aβ42 equals the largest clip value, flagged
        or not) and the Aβ42 NaN count of each table.

    Raises:
        ValueError: If any of the conditions above fails.
    """
    if list(main.columns) != list(adr0010.columns) or len(main) != len(adr0010):
        raise ValueError("ADR-0018 and ADR-0010 tables differ in shape or columns.")
    others = [c for c in main.columns if c != "abeta42"]
    try:
        pd.testing.assert_frame_equal(main[others], adr0010[others])
    except AssertionError as exc:
        raise ValueError(
            "ADR-0018 and ADR-0010 tables differ outside abeta42."
        ) from exc

    flagged = main[ABETA42_SATURATED_HIGH_COLUMN].to_numpy(dtype=bool)
    a_main = main["abeta42"].to_numpy(dtype=float)
    a_old = adr0010["abeta42"].to_numpy(dtype=float)
    if not np.array_equal(a_main[~flagged], a_old[~flagged], equal_nan=True):
        raise ValueError("abeta42 differs between the tables on unflagged rows.")
    if not np.isnan(a_old[flagged]).all():
        raise ValueError("The ADR-0010 table has non-NaN abeta42 on flagged rows.")
    mode = str(main.attrs.get("abeta42_upper_saturation", ""))
    if mode == "clip" and not np.isfinite(a_main[flagged]).all():
        raise ValueError("Clip mode left non-finite abeta42 on flagged rows.")

    clip_values = sorted({float(v) for v in a_main[flagged] if np.isfinite(v)})
    n_at_clip = int((a_main == clip_values[-1]).sum()) if clip_values else 0
    return {
        "n_flagged": int(flagged.sum()),
        "clip_values": clip_values,
        "n_at_clip_value": n_at_clip,
        "n_abeta42_nan_main": int(np.isnan(a_main).sum()),
        "n_abeta42_nan_adr0010": int(np.isnan(a_old).sum()),
    }


def _format_missingness_lines(missingness: pd.DataFrame) -> list[str]:
    """Render the missingness report as fixed-width text lines."""
    header = (
        f"{'variable':<20}{'n_missing':>10}{'pct':>8}"
        f"{'pct_event_1':>14}{'pct_event_0':>14}"
    )
    lines = [header, "-" * len(header)]
    for _, row in missingness.iterrows():
        lines.append(
            f"{str(row['variable']):<20}"
            f"{int(row['n_missing']):>10}"
            f"{float(row['pct_missing']):>8.2f}"
            f"{float(row['pct_missing_event_1']):>14.2f}"
            f"{float(row['pct_missing_event_0']):>14.2f}"
        )
    return lines


def _missingness_flags(
    missingness: pd.DataFrame,
    elecsys_audit: dict[str, dict[str, int]],
    expected_pct: dict[str, float],
) -> list[str]:
    """Flag variables with > 30% missing or > 5pp deviation from expectation."""
    flags: list[str] = []
    for _, row in missingness.iterrows():
        var = str(row["variable"])
        pct = float(row["pct_missing"])
        if pct > _HIGH_MISSINGNESS_FLAG_PCT:
            flags.append(
                f"REQUIRES DISCUSSION: {var} has {pct:.2f}% missing "
                f"(> {_HIGH_MISSINGNESS_FLAG_PCT:.0f}% threshold). "
                "Do not drop autonomously."
            )
        if var in expected_pct:
            expected = expected_pct[var]
            deviation = pct - expected
            if abs(deviation) > _DEVIATION_TOLERANCE_PCT:
                msg = (
                    f"DEVIATION: {var} missingness {pct:.2f}% deviates "
                    f"{deviation:+.2f}pp from expectation ({expected:.2f}%)."
                )
                if var in elecsys_audit:
                    audit = elecsys_audit[var]
                    n_input_nan = int(audit.get("n_input_nan", 0))
                    n_total = int(audit.get("n_total", 0))
                    msg += (
                        f" Source-level NaN before parsing: "
                        f"{n_input_nan}/{n_total}. "
                        "Compare with the <-/>-stripped counts above: under "
                        "ADR-0010 the saturated strings become NaN, under "
                        "ADR-0018 the Aβ42 '>X' strings are clipped. A "
                        "change in these counts between snapshots needs "
                        "investigation before the table is used."
                    )
                else:
                    msg += " Investigate before using the table."
                flags.append(msg)
    return flags


def _write_covariates_log(
    covariates: pd.DataFrame,
    missingness: pd.DataFrame,
    cohort_n: int,
    variant_check: dict[str, object],
    adr0010_path: Path,
    log_path: Path,
) -> None:
    """Persist the covariate audit log (with the Aβ42 recoding section)."""
    elecsys_audit = covariates.attrs.get("elecsys_audit", {})
    abeta42_mode = str(covariates.attrs.get("abeta42_upper_saturation", ""))

    lines: list[str] = [
        "ADNI baseline covariates audit (Aβ42 recoding, ADR-0018)",
        "====================================================================",
        f"Cohort N (input):          {cohort_n}",
        f"Covariates rows (output):  {len(covariates)}",
        f"Covariate columns:         {len(covariates.columns)} "
        f"({list(covariates.columns)})",
        "",
        "Elecsys CSF parser audit (per canonical column):",
        "  '<-stripped' values are recoded to NaN (ADR-0010) in every column.",
        "  '>-stripped' values are recoded to NaN (ADR-0010) for ttau and",
        f"  ptau181; for abeta42 the mode is {abeta42_mode!r}",
        "  (covariates.abeta42_upper_saturation; 'clip' = ADR-0018: the bound",
        "  itself, e.g. '>1700' -> 1700.0).",
        "  n_total       = total source values seen",
        "  n_input_nan   = NaN/empty in source before parsing",
        "  <-stripped    = lower-bound assay-limit strings (recoded to NaN)",
        "  >-stripped    = upper-bound assay-limit strings",
        "  >-clipped     = upper-bound strings replaced by their bound",
    ]
    for var, audit in elecsys_audit.items():
        lines.append(
            f"  {var:<10} "
            f"n_total={int(audit.get('n_total', 0)):>4}  "
            f"n_input_nan={int(audit.get('n_input_nan', 0)):>3}  "
            f"<-stripped={int(audit.get('n_lower_stripped', 0)):>3}  "
            f">-stripped={int(audit.get('n_upper_stripped', 0)):>3}  "
            f">-clipped={int(audit.get('n_upper_clipped', 0)):>3}"
        )

    lines += [
        "",
        "Aβ42 upper saturation (ADR-0018):",
        f"  mode of the main table:                 {abeta42_mode}",
        f"  {ABETA42_SATURATED_HIGH_COLUMN} == True:         "
        f"{variant_check['n_flagged']}",
        f"  distinct clipped values:                {variant_check['clip_values']}",
        "  abeta42 equal to the largest clipped value (flagged or not): "
        f"{variant_check['n_at_clip_value']}",
        "  abeta42 NaN in the main table:          "
        f"{variant_check['n_abeta42_nan_main']}",
        "  abeta42 NaN in the ADR-0010 table:      "
        f"{variant_check['n_abeta42_nan_adr0010']}",
        f"  ADR-0010 sensitivity table:             {adr0010_path.name}",
        "  Check passed: the two tables are identical except abeta42 on the",
        "  flagged rows (NaN under ADR-0010, the bound under ADR-0018).",
    ]

    lines += [
        "",
        "Missingness report (overall and stratified by event):",
        "",
    ]
    lines += _format_missingness_lines(missingness)

    flags = _missingness_flags(
        missingness, elecsys_audit, _expected_missingness(abeta42_mode)
    )
    lines += ["", "Flags:"]
    if flags:
        lines += [f"  - {flag}" for flag in flags]
    else:
        lines.append("  none")

    lines += [
        "",
        "RIDs in cohort with no baseline row in ADNIMERGE: 0 "
        "(extraction aborts otherwise; see "
        "`extract_covariates_from_tables`).",
        "RIDs in cohort with multiple baseline rows in ADNIMERGE: 0 "
        "(extraction aborts otherwise).",
    ]

    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote covariates audit log to %s", log_path)


@hydra.main(
    version_base=None, config_path="../configs", config_name="extract_covariates"
)
def main(cfg: DictConfig) -> None:
    """Extract and persist baseline covariates for the main cohort."""
    set_all_seeds(int(cfg.seed))
    logger.info("Extracting baseline covariates with seed=%d", int(cfg.seed))

    data_cfg = cfg.data
    adnimerge_path = Path(str(data_cfg.files.adnimerge))
    logger.info("Loading ADNIMERGE from %s", adnimerge_path)
    adnimerge = pd.read_csv(adnimerge_path, low_memory=False)
    cohort = pd.read_parquet(Path(str(data_cfg.outputs.cohort_parquet)))

    covariates = extract_covariates_from_tables(adnimerge, cohort, data_cfg)
    covariates_adr0010 = extract_covariates_from_tables(
        adnimerge, cohort, data_cfg, abeta42_upper_saturation=_ADR0010_MODE
    )
    # Raises before anything is written if the tables differ anywhere else.
    variant_check = check_abeta42_variants(covariates, covariates_adr0010)
    missingness = make_missingness_report(covariates, cohort)

    logger.info(
        "Final covariates: rows=%d, columns=%d, Aβ42 mode=%s, flagged=%s",
        len(covariates),
        len(covariates.columns),
        covariates.attrs["abeta42_upper_saturation"],
        variant_check["n_flagged"],
    )

    cov_path = Path(str(data_cfg.outputs.covariates_parquet))
    save_parquet(covariates, cov_path)
    logger.info("Wrote covariates to %s", cov_path)

    adr0010_path = Path(str(data_cfg.outputs.covariates_adr0010_parquet))
    save_parquet(covariates_adr0010, adr0010_path)
    logger.info("Wrote ADR-0010 sensitivity covariates to %s", adr0010_path)

    miss_path = Path(str(data_cfg.outputs.missingness_table))
    ensure_dir(miss_path.parent)
    missingness.to_csv(miss_path, index=False)
    logger.info("Wrote missingness report to %s", miss_path)

    log_path = Path(str(data_cfg.outputs.covariates_log))
    _write_covariates_log(
        covariates,
        missingness,
        len(cohort),
        variant_check,
        adr0010_path,
        log_path,
    )


if __name__ == "__main__":
    main()
