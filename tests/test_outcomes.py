"""Tests of the outcomes: converter follow-up, decline slopes, mixed slopes.

Synthetic ADNIMERGE tables throughout; the last test reads the written
outcome files and asserts counts only, skipping without them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from statsmodels.regression.mixed_linear_model import MixedLM

from tfm.data.adni import build_cohort_from_tables
from tfm.data.outcomes import (
    CENSOR_COLUMNS,
    cdrsb_slopes,
    converter_followup,
    decline_slopes,
    extended_mci_rids,
    fit_mixed_slopes,
    followup_table,
    ols_slopes,
    residual_followup,
    reverse_km,
    select_slopes,
    step_at,
    summarize_residual_followup,
    visits_long,
)

_ROOT = Path(__file__).resolve().parents[1]
_BASE = pd.Timestamp("2010-01-01")


def _row(
    rid: int,
    days: int,
    *,
    viscode: str = "mXX",
    dx: str | None = "MCI",
    cdrsb: float | None = 1.0,
    colprot: str = "ADNI2",
    dx_bl: str = "LMCI",
    base: pd.Timestamp = _BASE,
) -> dict[str, object]:
    date = base + pd.Timedelta(days=days)
    return {
        "RID": rid,
        "VISCODE": "bl" if days == 0 else viscode,
        "EXAMDATE": date.strftime("%Y-%m-%d"),
        "DX": dx,
        "DX_bl": dx_bl,
        "COLPROT": colprot,
        "CDRSB": cdrsb,
        "ADAS13": None if cdrsb is None else 10.0 + 2.0 * cdrsb,
        "Hippocampus": None,
    }


def _cohort_cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "cohort": {
                "baseline_dx_allowed": ["EMCI", "LMCI"],
                "min_censored_followup_days": 0,
                "baseline_visit_code": "bl",
                "adnimerge_visit_col": "VISCODE",
            }
        }
    )


# -----------------------------------------------------------------------------
# Converter follow-up
# -----------------------------------------------------------------------------


def _followup_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [
        # RID 1: converts at day 400, two DX visits after it, then a row
        # without DX (interim visit) that must not count.
        _row(1, 0),
        _row(1, 200),
        _row(1, 400, dx="Dementia"),
        _row(1, 700, dx="Dementia"),
        _row(1, 900, dx="MCI", colprot="ADNI3"),
        _row(1, 1000, dx=None, colprot="ADNI3"),
        # RID 2: converts at its last visit (no later visit): C = T.
        _row(2, 0),
        _row(2, 365),
        _row(2, 730, dx="Dementia", colprot="ADNI1"),
        # RID 3: censored, last DX visit at day 800, a later row without DX.
        _row(3, 0),
        _row(3, 400),
        _row(3, 800),
        _row(3, 950, dx=None),
        # RID 4 (other participant) sets the ends of ADNI1 and ADNI3.
        _row(4, 0, colprot="ADNI1", dx_bl="CN"),
        _row(4, 1500, colprot="ADNI1", dx_bl="CN"),
        _row(4, 3000, colprot="ADNI3", dx_bl="CN"),
    ]
    am = pd.DataFrame(rows)
    cohort = build_cohort_from_tables(am, {1, 2, 3}, _cohort_cfg())
    return am, cohort


def test_converter_censoring_after_event() -> None:
    am, cohort = _followup_tables()
    t = cohort.set_index("RID")["time_to_event_days"]
    ev = cohort.set_index("RID")["event"]
    assert ev.to_dict() == {1: 1, 2: 1, 3: 0}
    assert t.to_dict() == {1: 400, 2: 730, 3: 800}

    c = converter_followup(am, cohort)
    assert c.name == "censor_days"
    assert list(c.index) == [1, 2, 3]
    # Last visit with a DX (day 900); the row without DX at day 1000 is ignored.
    assert c[1] == 900
    # Converter without a later visit: C = T.
    assert c[2] == 730
    # Censored: C = T even though a later row without DX exists.
    assert c[3] == 800
    assert (c[ev == 1] >= t[ev == 1]).all()

    # Phase end = latest EXAMDATE of the last visit's COLPROT, any participant.
    pe = converter_followup(am, cohort, rule="phase_end")
    assert pe[1] == 3000  # ADNI3 ends at day 3000 (RID 4)
    assert pe[2] == 1500  # ADNI1 ends at day 1500 (RID 4)
    assert pe[3] == 800
    de = converter_followup(am, cohort, rule="data_end")
    assert de[1] == de[2] == 3000
    assert de[3] == 800

    table = followup_table(am, cohort)
    assert list(table.columns) == [
        "RID",
        "event",
        "time_to_event_days",
        *CENSOR_COLUMNS.values(),
        "n_visits_after_event",
    ]
    assert table.set_index("RID")["n_visits_after_event"].to_dict() == {
        1: 2,
        2: 0,
        3: 0,
    }
    assert table["c_last_visit_days"].tolist() == [900, 730, 800]


def test_converter_censoring_rejects_inconsistent_inputs() -> None:
    am, cohort = _followup_tables()
    bad = cohort.copy()
    bad.loc[bad["RID"] == 2, "time_to_event_days"] = 900  # after its last visit
    with pytest.raises(ValueError, match="C_i < T_i"):
        converter_followup(am, bad)
    with pytest.raises(ValueError, match="Unknown rule"):
        converter_followup(am, cohort, rule="infinite")
    no_visits = am[am["RID"] != 2]
    with pytest.raises(ValueError, match="no post-baseline visit"):
        converter_followup(no_visits, cohort)


def test_reverse_km_and_step() -> None:
    # Follow-up ends at 1 and 3; a conversion at 2 censors the follow-up.
    times, g = reverse_km([1, 2, 3], [0, 1, 0])
    assert np.allclose(times, [1, 2, 3])
    assert np.allclose(g, [2 / 3, 2 / 3, 0.0])
    assert np.allclose(step_at(times, g, [0.5, 1, 2.9, 3, 9]), [1, 2 / 3, 2 / 3, 0, 0])
    # Tie at 2: the conversion leaves the risk set first.
    _, g_tie = reverse_km([1, 2, 2, 3], [0, 1, 0, 0])
    assert np.allclose(g_tie, [0.75, 0.375, 0.0])


def _simulated_followup(
    n: int, informative: bool, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t_event = rng.exponential(1500.0, n)
    c_true = rng.uniform(300.0, 3000.0, n)
    event = t_event <= c_true
    time = np.where(event, t_event, c_true)
    censor = c_true.copy()
    if informative:
        # Converters leave soon after converting.
        censor[event] = time[event] + rng.uniform(0.0, 200.0, int(event.sum()))
        censor = np.minimum(censor, c_true)
    return np.round(time), event.astype(int), np.round(censor)


def test_residual_followup_detects_informative_censoring() -> None:
    horizons = [365.0, 730.0]
    for informative in (False, True):
        time, event, censor = _simulated_followup(4000, informative, seed=7)
        per = residual_followup(time, event, censor, time, event, horizons)
        assert len(per) == int(event.sum())
        s = summarize_residual_followup(per, horizons)
        h = s["horizons"]["365"]
        if informative:
            assert s["share_below"] > 0.9
            assert h["observed"] < h["expected"] - 0.3
            assert h["z"] < -10
        else:
            assert 0.4 < s["share_below"] <= 0.52
            assert abs(h["observed"] - h["expected"]) < 0.03
    with pytest.raises(ValueError, match="C_i >= T_i"):
        residual_followup([5, 3], [1, 0], [4, 3], [5, 3], [1, 0])


# -----------------------------------------------------------------------------
# Decline slopes
# -----------------------------------------------------------------------------


def _slope_table() -> pd.DataFrame:
    rows = []
    # RID 10: CDR-SB = 1 + 0.5 t (+ noise), visits within 4 years.
    for d, y in [(0, 1.0), (365, 1.6), (730, 1.9), (1096, 2.6), (1461, 3.0)]:
        rows.append(_row(10, d, cdrsb=y))
    # RID 20: a different trajectory.
    for d, y in [(0, 0.5), (365, 0.5), (730, 1.0)]:
        rows.append(_row(20, d, cdrsb=y))
    return pd.DataFrame(rows)


def test_slope_uses_only_own_visits() -> None:
    am = _slope_table()
    s = cdrsb_slopes(am, [10, 20])
    own = am[am["RID"] == 10]
    t = (pd.to_datetime(own["EXAMDATE"]) - _BASE).dt.days / 365.25
    expected = np.polyfit(t.to_numpy(), own["CDRSB"].to_numpy(), 1)
    assert s.loc[10, "slope"] == pytest.approx(expected[0], rel=1e-12)
    assert s.loc[10, "intercept"] == pytest.approx(expected[1], rel=1e-12)
    assert s.loc[10, "n_visits"] == 5

    # Changing, adding or removing another patient's visits changes nothing.
    other = am.copy()
    other.loc[other["RID"] == 20, "CDRSB"] = [9.0, 3.0, 0.0]
    extra = pd.DataFrame([_row(20, 900, cdrsb=7.0), _row(30, 0, cdrsb=2.0)])
    for variant in (other, pd.concat([am, extra], ignore_index=True)):
        s2 = cdrsb_slopes(variant, [10, 20])
        assert s2.loc[10].equals(s.loc[10])
    assert cdrsb_slopes(am[am["RID"] == 10], [10]).loc[10].equals(s.loc[10])
    # The same slope is obtained if the patient comes alone or in another order.
    assert cdrsb_slopes(am, [20, 10]).loc[10].equals(s.loc[10])


def test_slope_requires_min_visits() -> None:
    rows = [
        _row(1, 0, cdrsb=1.0),
        _row(1, 365, cdrsb=2.0),  # two visits only
        _row(2, 0, cdrsb=1.0),
        _row(2, 365, cdrsb=None),  # missing value does not count
        _row(2, 730, cdrsb=2.0),
        _row(3, 0, cdrsb=1.0),
        _row(3, 365, cdrsb=1.5),
        _row(3, 730, cdrsb=2.0),  # exactly three
        _row(4, 0, cdrsb=None),  # baseline row, no CDR-SB at all
    ]
    s = cdrsb_slopes(pd.DataFrame(rows), [1, 2, 3, 4], min_visits=3)
    assert s["valid"].to_dict() == {1: False, 2: False, 3: True, 4: False}
    assert s.loc[[1, 2, 4], "slope"].isna().all()
    assert s["n_visits"].to_dict() == {1: 2, 2: 2, 3: 3, 4: 0}
    assert s.loc[3, "slope"] == pytest.approx(0.5 * 365.25 / 365, rel=1e-12)
    s2 = cdrsb_slopes(pd.DataFrame(rows), [1, 2, 3], min_visits=2)
    assert s2["valid"].all()


def test_slope_window() -> None:
    rows = [
        _row(5, 0, cdrsb=0.0),
        _row(5, 365, cdrsb=1.0),
        _row(5, 1461, cdrsb=4.0),  # exactly 4.0 years: inside
        _row(5, 1462, cdrsb=40.0),  # just past 4 years: outside
        _row(5, 2200, cdrsb=60.0),
    ]
    am = pd.DataFrame(rows)
    # A row dated before the baseline is never used.
    early = _row(5, -30, viscode="sc", cdrsb=100.0)
    am = pd.concat([am, pd.DataFrame([early])], ignore_index=True)

    long = visits_long(am, [5], window_years=4.0)
    assert long["t_years"].max() == pytest.approx(4.0)
    assert long["t_years"].min() == 0.0
    assert len(long) == 3
    s = cdrsb_slopes(am, [5])
    assert s.loc[5, "n_visits"] == 3
    assert s.loc[5, "span_years"] == pytest.approx(4.0)
    assert s.loc[5, "slope"] == pytest.approx(1.0, rel=1e-3)

    all_visits = decline_slopes(am, [5], window_years=None)
    assert all_visits.loc[5, "n_visits"] == 5
    assert all_visits.loc[5, "slope"] > 5
    s2 = cdrsb_slopes(am, [5], window_years=1)
    assert s2.loc[5, "n_visits"] == 2
    assert not s2.loc[5, "valid"]


def test_ols_slopes_needs_span_and_other_measures() -> None:
    long = pd.DataFrame({"RID": [1, 1, 1], "t_years": [1.0, 1.0, 1.0], "y": [1, 2, 3]})
    s = ols_slopes(long, [1])
    assert not s.loc[1, "valid"]
    am = _slope_table()
    adas = decline_slopes(am, [10], measure="adas13")
    assert adas.loc[10, "slope"] == pytest.approx(
        2.0 * cdrsb_slopes(am, [10]).loc[10, "slope"]
    )
    with pytest.raises(ValueError, match="Unknown measure"):
        decline_slopes(am, [10], measure="mmse")
    with pytest.raises(ValueError, match="no baseline row"):
        cdrsb_slopes(am, [10, 99])


def test_select_slopes_and_extended_rids() -> None:
    slopes = pd.DataFrame(
        {
            "RID": [1, 2, 3, 1, 2],
            "measure": ["cdrsb"] * 3 + ["adas13"] * 2,
            "window_years": [4.0, 4.0, 4.0, 4.0, np.inf],
            "slope": [0.1, np.nan, 0.3, 1.0, 2.0],
            "valid": [True, False, True, True, True],
            "in_main_cohort": [True, True, False, True, True],
        }
    )
    assert select_slopes(slopes).to_dict() == {1: 0.1}
    assert select_slopes(slopes, main_only=False).to_dict() == {1: 0.1, 3: 0.3}
    assert select_slopes(slopes, measure="adas13", window_years=np.inf).to_dict() == {
        2: 2.0
    }

    am = pd.DataFrame(
        {
            "RID": [1, 1, 2, 3, 4, 5],
            "DX_bl": ["LMCI", "LMCI", "EMCI", "CN", "AD", None],
        }
    )
    assert extended_mci_rids(am, [1, 2, 3, 5, 6], ["EMCI", "LMCI"]) == [1, 2]


# -----------------------------------------------------------------------------
# Mixed-model slopes
# -----------------------------------------------------------------------------


def _mixed_long(n: int, seed: int, rid0: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, b = rng.normal(1.0, 1.0), rng.normal(0.5, 0.4)
        for t in np.sort(rng.uniform(0.0, 4.0, 5)):
            rows.append((rid0 + i, float(t), a + b * t + rng.normal(0.0, 0.5)))
    return pd.DataFrame(rows, columns=["RID", "t_years", "y"])


def test_mixed_model_fit_on_train() -> None:
    train = _mixed_long(60, seed=1)
    test = _mixed_long(20, seed=2, rid0=1000)
    fit = fit_mixed_slopes(train, test)
    assert fit.attrs["converged"]
    assert (fit["split"] == "train").sum() == 60
    assert (fit["split"] == "test").sum() == 20

    # Parameters come from train only: changing the test data moves nothing
    # but the test patients' own predictions.
    test2 = test.copy()
    test2["y"] = test2["y"] * 3.0 + 5.0
    fit2 = fit_mixed_slopes(train, test2)
    for key in ("fe_intercept", "fe_slope", "scale"):
        assert fit2.attrs[key] == fit.attrs[key]
    assert np.array_equal(fit2.attrs["cov_re"], fit.attrs["cov_re"])
    tr1 = fit[fit["split"] == "train"].reset_index(drop=True)
    tr2 = fit2[fit2["split"] == "train"].reset_index(drop=True)
    pd.testing.assert_frame_equal(tr1, tr2)
    assert not np.allclose(
        fit.loc[fit["split"] == "test", "slope"],
        fit2.loc[fit2["split"] == "test", "slope"],
    )

    # The fit equals statsmodels on train alone; train BLUPs equal its
    # random effects.
    exog = np.column_stack([np.ones(len(train)), train["t_years"]])
    ref = MixedLM(
        train["y"].to_numpy(), exog, groups=train["RID"].to_numpy(), exog_re=exog
    ).fit(reml=True)
    assert fit.attrs["fe_slope"] == pytest.approx(float(ref.fe_params[1]))
    re = ref.random_effects
    for rid, slope in tr1.set_index("RID")["slope"].items():
        assert slope == pytest.approx(float(ref.fe_params[1]) + float(re[rid].iloc[1]))

    # A test patient's prediction uses only its own visits.
    one = test[test["RID"] == 1000]
    alone = fit_mixed_slopes(train, one)
    a = alone[alone["split"] == "test"].set_index("RID")["slope"]
    b = fit[fit["split"] == "test"].set_index("RID")["slope"]
    assert a[1000] == pytest.approx(b[1000], rel=1e-12)

    with pytest.raises(ValueError, match="both train and test"):
        fit_mixed_slopes(train, train.head(5))


# -----------------------------------------------------------------------------
# Real outputs (counts only)
# -----------------------------------------------------------------------------


def _interim(name: str) -> Path:
    return _ROOT / "data" / "interim" / name


@pytest.mark.skipif(
    not _interim("converter_followup.parquet").exists()
    or not _interim("decline_slopes.parquet").exists(),
    reason="outcome files not written (run 04c_build_outcomes)",
)
def test_real_outcomes_files() -> None:
    """The written outcome files; every assertion is on a count."""
    fu = pd.read_parquet(_interim("converter_followup.parquet"))
    conv = fu[fu["event"] == 1]
    cens = fu[fu["event"] == 0]
    shape = (len(fu), len(conv), len(cens))
    assert shape == (339, 170, 169)
    n_bad = {
        col: int((conv[col] < conv["time_to_event_days"]).sum())
        + int((cens[col] != cens["time_to_event_days"]).sum())
        for col in CENSOR_COLUMNS.values()
    }
    assert n_bad == {col: 0 for col in CENSOR_COLUMNS.values()}

    sl = pd.read_parquet(_interim("decline_slopes.parquet"))
    prim = select_slopes(sl)
    v = prim.to_numpy(dtype=float)
    n_valid = int(v.size)
    q = [round(float(x), 2) for x in np.percentile(v, [25, 50, 75])]
    assert n_valid == 336
    assert q == [-0.02, 0.29, 0.88]
    n_ext = int(select_slopes(sl, main_only=False).size)
    n_ext_rids = int(sl["RID"].nunique())
    assert (n_ext, n_ext_rids) == (386, 417)
