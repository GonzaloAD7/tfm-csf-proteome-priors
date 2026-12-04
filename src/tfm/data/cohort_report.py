"""Descriptive cohort figures and tables.

Pure functions over in-memory tables; the I/O lives in
``scripts/10b_cohort_figures.py``. Nothing here uses the proteome or fits a
predictive model: the counts of the cohort flow diagram, Kaplan–Meier curves
of conversion and the descriptive Table 1 (converters against censored
patients). Outputs are aggregates only.

* :func:`cohort_flow_counts` — every count of the flow from the participants
  with a CSF SomaScan sample to the analysis cohorts (ADR-0007, ADR-0019).
* :func:`km_curve`, :func:`number_at_risk` and :func:`logrank` — Kaplan–Meier
  with its log-log interval (scikit-survival), patients at risk and the
  log-rank test.
* :func:`table1` — median [IQR] or counts (%) by group, with the
  Mann–Whitney or χ² p-value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sksurv.compare import compare_survival
from sksurv.nonparametric import kaplan_meier_estimator

from tfm.evaluation.metrics import make_structured_target

FloatArray = npt.NDArray[np.float64]


def cohort_flow_counts(
    somascan: pd.DataFrame,
    dx_bl: pd.Series,
    n403: pd.DataFrame,
    n339: pd.DataFrame,
    slopes: pd.DataFrame,
    *,
    allowed_dx: Iterable[str],
    baseline_code: str,
    min_followup_days: int,
) -> dict[str, int]:
    """Counts of the cohort flow diagram.

    Args:
        somascan: One row per SomaScan sample with ``RID`` and ``visit``.
        dx_bl: Baseline diagnosis (``DX_bl``) indexed by ``RID``.
        n403: The cohort without the follow-up filter (``RID``, ``event``,
            ``time_to_event_days``).
        n339: The main cohort (same columns).
        slopes: Decline slopes of the primary outcome (CDR-SB, 4 years), one
            row per patient of the extended cohort with ``RID``, ``valid`` and
            ``in_main_cohort``.
        allowed_dx: Baseline diagnoses of mild cognitive impairment.
        baseline_code: Visit code of the baseline sample (``bl``).
        min_followup_days: Minimum follow-up of the censored (730).

    Returns:
        Counts keyed by name (see the code); every one is a number of
        patients except ``samples``.

    Raises:
        ValueError: If the tables contradict each other.
    """
    allowed = set(allowed_dx)
    rids = pd.Index(somascan["RID"].astype(int).unique())
    dx = dx_bl.reindex(rids)
    mci = set(dx[dx.isin(allowed)].index.astype(int))
    with_bl = set(somascan.loc[somascan["visit"] == baseline_code, "RID"].astype(int))
    rid403 = set(n403["RID"].astype(int))
    rid339 = set(n339["RID"].astype(int))
    if rid403 != (mci & with_bl):
        raise ValueError(
            "The 403 cohort is not the MCI patients with a baseline sample."
        )
    if not rid339 <= rid403:
        raise ValueError("The main cohort is not inside the 403 cohort.")
    dropped = n403[~n403["RID"].isin(rid339)]
    n_short = int(
        (
            (dropped["event"] == 0)
            & (dropped["time_to_event_days"] < min_followup_days)
        ).sum()
    )
    if n_short != len(dropped):
        raise ValueError("Some patients left out of the main cohort are not short.")
    valid = slopes[slopes["valid"].astype(bool)]
    counts = {
        "samples": int(len(somascan)),
        "participants": int(rids.size),
        "cn": int((dx == "CN").sum()),
        "ad": int((dx == "AD").sum()),
        "other_dx": int((~dx.isin(allowed | {"CN", "AD"})).sum()),
        "mci": len(mci),
    }
    for code in sorted(allowed):
        counts[f"mci_{code.lower()}"] = int((dx == code).sum())
    counts.update(
        {
            "mci_without_bl": len(mci - with_bl),
            "n403": len(rid403),
            "n403_events": int(n403["event"].sum()),
            "dropped_short": len(dropped),
            "dropped_no_followup": int((dropped["time_to_event_days"] == 0).sum()),
            "n339": len(rid339),
            "n339_events": int(n339["event"].sum()),
            "n339_censored": int((n339["event"] == 0).sum()),
            "decline_main": int(valid["in_main_cohort"].astype(bool).sum()),
            "extended": int(len(slopes)),
            "decline_extended": int(len(valid)),
        }
    )
    counts["decline_main_invalid"] = counts["n339"] - counts["decline_main"]
    counts["decline_extended_invalid"] = counts["extended"] - counts["decline_extended"]
    if counts["extended"] != counts["mci"]:
        raise ValueError("The extended decline cohort is not the MCI participants.")
    return counts


@dataclass(frozen=True)
class KMCurve:
    """A Kaplan–Meier curve with its pointwise log-log 95% interval."""

    time: FloatArray
    survival: FloatArray
    low: FloatArray
    high: FloatArray


def km_curve(time: npt.ArrayLike, event: npt.ArrayLike) -> KMCurve:
    """Kaplan–Meier of conversion-free survival (scikit-survival, log-log CI)."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event).astype(bool)
    x, y, ci = kaplan_meier_estimator(e, t, conf_type="log-log")
    return KMCurve(
        time=np.asarray(x, dtype=np.float64),
        survival=np.asarray(y, dtype=np.float64),
        low=np.asarray(ci[0], dtype=np.float64),
        high=np.asarray(ci[1], dtype=np.float64),
    )


def survival_at(curve: KMCurve, t: float) -> float:
    """Ŝ(t) of a step curve (1 before the first time)."""
    idx = int(np.searchsorted(curve.time, t, side="right")) - 1
    return 1.0 if idx < 0 else float(curve.survival[idx])


def number_at_risk(time: npt.ArrayLike, times: Sequence[float]) -> list[int]:
    """Patients still followed (T ≥ t) at each of ``times``."""
    t = np.asarray(time, dtype=np.float64)
    return [int((t >= float(u)).sum()) for u in times]


def logrank(
    time: npt.ArrayLike, event: npt.ArrayLike, group: npt.ArrayLike
) -> tuple[float, float]:
    """Log-rank test between groups: ``(chi2, p)`` (scikit-survival)."""
    y = make_structured_target(np.asarray(event).astype(int), np.asarray(time))
    chi2, p = compare_survival(y, np.asarray(group))
    return float(chi2), float(p)


# -----------------------------------------------------------------------------
# Table 1.
# -----------------------------------------------------------------------------


def _dec(x: float, decimals: int) -> str:
    text = f"{x:,.{decimals}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


def _median_iqr(values: pd.Series, decimals: int) -> str:
    v = values.dropna().to_numpy(dtype=np.float64)
    q1, q2, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return f"{_dec(q2, decimals)} [{_dec(q1, decimals)}–{_dec(q3, decimals)}]"


def _count_pct(mask: pd.Series) -> str:
    n = int(mask.sum())
    pct = 100.0 * n / len(mask) if len(mask) else float("nan")
    return f"{n} ({_dec(pct, 1)} %)"


def table1(
    data: pd.DataFrame,
    group: str,
    variables: Sequence[Mapping[str, Any]],
    labels: Mapping[Any, str],
) -> pd.DataFrame:
    """Table 1: one row per variable (or category), by group.

    Args:
        data: One row per patient with the group column and the variables.
        group: Column holding the group (two values).
        variables: Each ``{"column", "label", "kind"}`` with ``kind``
            ``continuous`` (median [IQR], Mann–Whitney U, two-sided; optional
            ``decimals``), ``binary`` (count (%) of ``value``; χ² with Yates'
            correction, or Fisher's exact test when an expected count is
            below 5) or ``categorical`` (one row per level in ``levels``; χ²
            over the full table).
        labels: Display name of each group value, in column order.

    Returns:
        Columns ``variable``, ``level``, ``total``, one per group label,
        ``p`` and ``test`` (aggregates only).
    """
    groups = list(labels)
    rows: list[dict[str, Any]] = []
    for var in variables:
        column, label, kind = str(var["column"]), str(var["label"]), str(var["kind"])
        x = data[column]
        if kind == "continuous":
            nd = int(var.get("decimals", 1))
            parts = [x[data[group] == g].dropna() for g in groups]
            p = float(stats.mannwhitneyu(*parts, alternative="two-sided").pvalue)
            row: dict[str, Any] = {
                "variable": label,
                "level": "",
                "total": _median_iqr(x, nd),
            }
            row.update(
                {
                    labels[g]: _median_iqr(part, nd)
                    for g, part in zip(groups, parts, strict=True)
                }
            )
            row.update({"p": p, "test": "Mann–Whitney", "n": int(x.notna().sum())})
            rows.append(row)
        elif kind in ("binary", "categorical"):
            levels = [var["value"]] if kind == "binary" else list(var["levels"])
            keep = x.notna()
            table = pd.crosstab(x[keep], data.loc[keep, group]).reindex(
                index=list(x[keep].unique()), columns=groups, fill_value=0
            )
            expected = stats.contingency.expected_freq(table.to_numpy())
            if table.shape == (2, 2) and (expected < 5).any():
                p = float(stats.fisher_exact(table.to_numpy())[1])
                test = "Fisher"
            else:
                p = float(stats.chi2_contingency(table.to_numpy())[1])
                test = "χ²"
            for k, level in enumerate(levels):
                row = {
                    "variable": label,
                    "level": (
                        str(var.get("level_labels", {}).get(level, level))
                        if kind == "categorical"
                        else ""
                    ),
                    "total": _count_pct(x[keep] == level),
                }
                for g in groups:
                    sub = x[keep & (data[group] == g)]
                    row[labels[g]] = _count_pct(sub == level)
                row.update(
                    {
                        "p": p if k == 0 else float("nan"),
                        "test": test if k == 0 else "",
                        "n": int(keep.sum()),
                    }
                )
                rows.append(row)
        else:
            raise ValueError(f"Unknown kind {kind!r} for {column!r}.")
    return pd.DataFrame(rows)
