"""Unit tests for the shared survival metrics and bootstrap.

All synthetic; no external data. Pins the discrimination metrics
(:mod:`tfm.evaluation.metrics`) and the bootstrap CI
(:mod:`tfm.evaluation.bootstrap`) that the whole ablation depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import special
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator

from tfm.evaluation.bootstrap import BootstrapCI, bootstrap_cindex
from tfm.evaluation.metrics import (
    brier_ipcw,
    calibration_at,
    comparable_pairs,
    concordance,
    concordance_by_fold,
    concordance_counts,
    integrated_brier,
    make_structured_target,
    pair_concordance,
    time_dependent_auc,
    uno_c,
    within_fold_concordance,
)


def _toy(
    n: int = 300, seed: int = 0, signal: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """Return (structured target, risk scores) with a learnable signal."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    lp = signal * z
    base_years = 4.0
    t_years = rng.exponential(scale=base_years / np.exp(lp - lp.mean()))
    c_years = rng.uniform(1.0, 8.0, size=n)
    event = t_years <= c_years
    time_days = np.minimum(t_years, c_years) * 365.0
    y = make_structured_target(event, time_days)
    return y, lp


# ---------------------------------------------------------------------------
# make_structured_target
# ---------------------------------------------------------------------------


def test_make_structured_target_fields() -> None:
    y = make_structured_target([1, 0, 1], [10.0, 20.0, 30.0])
    assert y.dtype.names == ("event", "time")
    assert y["event"].dtype == bool
    assert np.issubdtype(y["time"].dtype, np.floating)
    assert list(y["event"]) == [True, False, True]
    assert list(y["time"]) == [10.0, 20.0, 30.0]


# ---------------------------------------------------------------------------
# concordance
# ---------------------------------------------------------------------------


def test_concordance_perfect_ranking() -> None:
    # All events; risk decreasing with time => higher risk = shorter time.
    y = make_structured_target([1, 1, 1, 1], [1.0, 2.0, 3.0, 4.0])
    risk = np.array([4.0, 3.0, 2.0, 1.0])
    assert concordance(y, risk) == pytest.approx(1.0)


def test_concordance_reversed_ranking_is_zero() -> None:
    y = make_structured_target([1, 1, 1, 1], [1.0, 2.0, 3.0, 4.0])
    risk = np.array([1.0, 2.0, 3.0, 4.0])  # higher risk = longer time
    assert concordance(y, risk) == pytest.approx(0.0)


def test_concordance_recovers_signal() -> None:
    y, lp = _toy(n=400, seed=1, signal=2.0)
    assert concordance(y, lp) > 0.7


# ---------------------------------------------------------------------------
# time_dependent_auc
# ---------------------------------------------------------------------------


def test_time_dependent_auc_in_range_is_finite() -> None:
    y, lp = _toy(n=400, seed=2, signal=2.0)
    # 36 months ~ 1096 days, well within the 0-2920 day support.
    auc = time_dependent_auc(y, y, lp, [1096.0])
    assert auc.shape == (1,)
    assert np.isfinite(auc[0])
    assert auc[0] > 0.6  # strong signal => discriminating


def test_time_dependent_auc_out_of_range_is_nan() -> None:
    y, lp = _toy(n=200, seed=3, signal=1.5)
    far = 200 * 30.4375  # ~6088 days, beyond the max follow-up
    auc = time_dependent_auc(y, y, lp, [far])
    assert np.isnan(auc[0])


def test_time_dependent_auc_mixed_horizons() -> None:
    y, lp = _toy(n=300, seed=4, signal=1.5)
    auc = time_dependent_auc(y, y, lp, [1096.0, 200 * 30.4375])
    assert np.isfinite(auc[0])
    assert np.isnan(auc[1])


# ---------------------------------------------------------------------------
# bootstrap_cindex
# ---------------------------------------------------------------------------


def test_bootstrap_cindex_reproducible() -> None:
    y, lp = _toy(n=300, seed=5, signal=1.5)
    a = bootstrap_cindex(y, lp, n_boot=200, seed=11)
    b = bootstrap_cindex(y, lp, n_boot=200, seed=11)
    assert a == b
    assert isinstance(a, BootstrapCI)


def test_bootstrap_cindex_brackets_point() -> None:
    y, lp = _toy(n=400, seed=6, signal=2.0)
    res = bootstrap_cindex(y, lp, n_boot=400, seed=7)
    assert 0.0 <= res.low <= res.high <= 1.0
    assert res.low <= res.point <= res.high


def test_bootstrap_cindex_seed_changes_interval() -> None:
    y, lp = _toy(n=300, seed=8, signal=1.0)
    a = bootstrap_cindex(y, lp, n_boot=200, seed=1)
    b = bootstrap_cindex(y, lp, n_boot=200, seed=2)
    assert a.point == pytest.approx(b.point)  # point estimate is seed-free
    assert (a.low, a.high) != (b.low, b.high)


def test_bootstrap_cindex_length_mismatch_raises() -> None:
    y = make_structured_target([1, 0, 1], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="length mismatch"):
        bootstrap_cindex(y, np.array([0.1, 0.2]), n_boot=10, seed=0)


# ---------------------------------------------------------------------------
# Harrell's counts and the within-fold C
# ---------------------------------------------------------------------------


def _tied_sample(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer times and rounded risks, so ties in time and risk are common."""
    rng = np.random.default_rng(seed)
    time = rng.integers(1, 30, size=n).astype(float)
    event = rng.random(n) < 0.55
    risk = np.round(rng.normal(size=n), 1)
    return time, event, risk


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_concordance_counts_match_sksurv(seed: int) -> None:
    time, event, risk = _tied_sample(150, seed)
    n_conc, n_comp = concordance_counts(time, event, risk)
    c, concordant, discordant, tied_risk, _ = concordance_index_censored(
        event, time, risk
    )
    assert n_conc == pytest.approx(concordant + 0.5 * tied_risk)
    assert n_comp == concordant + discordant + tied_risk
    assert n_conc / n_comp == pytest.approx(c)


def test_comparable_pairs_tie_conventions() -> None:
    # 0: event at 5; 1: censored at 5; 2: event at 5; 3: censored at 2.
    time = np.array([5.0, 5.0, 5.0, 2.0])
    event = np.array([1, 0, 1, 0])
    p = comparable_pairs(time, event)
    # An event is comparable to a patient censored at the same time ...
    assert p[0, 1] and p[2, 1]
    # ... but not to another event at the same time, nor to itself.
    assert not p[0, 2] and not p[2, 0] and not p.diagonal().any()
    # Censored patients are never the earlier member; earlier censoring
    # makes no pair.
    assert not p[1].any() and not p[3].any() and not p[:, 3].any()
    assert p.sum() == 2


def test_concordance_counts_ties_in_risk_count_half() -> None:
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1, 1, 1])
    n_conc, n_comp = concordance_counts(time, event, [1.0, 1.0, 0.0])
    # Pairs (0,1) tie -> 0.5, (0,2) and (1,2) concordant -> 1 each.
    assert (n_conc, n_comp) == (2.5, 3)


def test_concordance_counts_without_comparable_pairs() -> None:
    assert concordance_counts([1.0, 2.0], [0, 0], [0.3, 0.1]) == (0.0, 0)


def test_within_fold_c_equals_weighted_mean() -> None:
    time, event, risk = _tied_sample(300, seed=11)
    folds = np.repeat(np.arange(5), 60)
    cw = within_fold_concordance(time, event, risk, folds)

    weights, c_folds = [], []
    for k in range(5):
        m = folds == k
        c, conc, disc, tied, _ = concordance_index_censored(event[m], time[m], risk[m])
        weights.append(conc + disc + tied)
        c_folds.append(c)
    expected = float(np.average(c_folds, weights=weights))
    assert cw == pytest.approx(expected)

    table = concordance_by_fold(time, event, risk, folds)
    assert list(table["fold"]) == [0, 1, 2, 3, 4]
    assert table["c_harrell"].to_numpy() == pytest.approx(c_folds)
    assert list(table["n_comparable"]) == weights
    assert list(table["n"]) == [60] * 5


def test_within_fold_c_ignores_cross_fold_pairs() -> None:
    # Two folds, each ranked perfectly by its own model, on different scales:
    # fold "b" gives every patient a lower score than fold "a", although its
    # patients convert earlier. Pooling would count those cross-fold pairs.
    time = np.array([10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0])
    event = np.ones(8, dtype=int)
    risk = np.array([4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0])
    folds = np.array(["a"] * 4 + ["b"] * 4)
    assert within_fold_concordance(time, event, risk, folds) == pytest.approx(1.0)
    y = make_structured_target(event, time)
    assert concordance(y, risk) < 0.5  # rank-pooled C is misled

    # An increasing transform of one fold's scores leaves C_w unchanged.
    rng = np.random.default_rng(3)
    time2, event2, risk2 = _tied_sample(120, seed=5)
    folds2 = np.repeat([0, 1], 60)
    base = within_fold_concordance(time2, event2, risk2, folds2)
    shifted = risk2.copy()
    shifted[folds2 == 1] = np.exp(shifted[folds2 == 1]) * 1e3 + rng.normal()
    assert within_fold_concordance(time2, event2, shifted, folds2) == pytest.approx(
        base
    )


def test_within_fold_c_single_fold_equals_harrell() -> None:
    time, event, risk = _tied_sample(100, seed=7)
    y = make_structured_target(event, time)
    cw = within_fold_concordance(time, event, risk, np.zeros(100, dtype=int))
    assert cw == pytest.approx(concordance(y, risk))


def test_within_fold_c_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        within_fold_concordance([1.0, 2.0], [1, 0], [0.1], [0, 0])
    with pytest.raises(ValueError, match="fold_ids"):
        within_fold_concordance([1.0, 2.0], [1, 0], [0.1, 0.2], [0])
    with pytest.raises(ValueError, match="0/1"):
        within_fold_concordance([1.0, 2.0], [2, 0], [0.1, 0.2], [0, 0])


def test_pair_matrices_quadratic_form_equals_resampled_counts() -> None:
    # The identity paired_bootstrap_cw relies on: with multiplicities w, the
    # counts of the resampled sample are w'Cw and w'Pw.
    time, event, risk = _tied_sample(40, seed=13)
    w = np.random.default_rng(1).multinomial(40, np.full(40, 1 / 40))
    p = comparable_pairs(time, event)
    c = pair_concordance(risk, p)
    idx = np.repeat(np.arange(40), w)
    n_conc, n_comp = concordance_counts(time[idx], event[idx], risk[idx])
    assert w @ c @ w == pytest.approx(n_conc)
    assert w @ p.astype(float) @ w == pytest.approx(n_comp)


# ---------------------------------------------------------------------------
# IPCW metrics
# ---------------------------------------------------------------------------


def _continuous_sample(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Untied continuous times with independent censoring, plus a risk."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t_event = rng.exponential(1000.0 / np.exp(0.7 * x))
    t_cens = rng.uniform(200.0, 2500.0, size=n)
    return np.minimum(t_event, t_cens), t_event <= t_cens, x


def _censoring_km(train_time: np.ndarray, train_event: np.ndarray):
    """Hand-made Kaplan–Meier of the censoring (untied times)."""
    cens_times = np.sort(train_time[~train_event])

    def g(t: float) -> float:
        out = 1.0
        for c in cens_times[cens_times <= t]:
            out *= 1.0 - 1.0 / np.sum(train_time >= c)
        return out

    return g


def test_ipcw_fit_on_train() -> None:
    tr_time, tr_event, _ = _continuous_sample(150, seed=21)
    te_time, te_event, te_risk = _continuous_sample(60, seed=22)
    keep = te_time < tr_time.max()  # G is defined only inside train follow-up
    te_time, te_event, te_risk = te_time[keep], te_event[keep], te_risk[keep]
    y_train = make_structured_target(tr_event, tr_time)
    y_test = make_structured_target(te_event, te_time)
    g = _censoring_km(tr_time, tr_event)  # weights from TRAIN only

    # Uno's C with tau, by hand.
    tau = float(np.quantile(te_time, 0.8))
    num = den = 0.0
    for i in range(te_time.size):
        if not te_event[i] or te_time[i] >= tau:
            continue
        w = g(te_time[i]) ** -2
        for j in range(te_time.size):
            if te_time[i] < te_time[j]:
                den += w
                num += w * (te_risk[i] > te_risk[j])
    assert uno_c(y_train, y_test, te_risk, tau) == pytest.approx(num / den)

    # Brier at t, by hand.
    t = float(np.median(te_time))
    surv = 1.0 / (1.0 + np.exp(te_risk))
    terms = [
        (
            surv[i] ** 2 / g(te_time[i])
            if te_time[i] <= t and te_event[i]
            else ((1.0 - surv[i]) ** 2 / g(t) if te_time[i] > t else 0.0)
        )
        for i in range(te_time.size)
    ]
    assert brier_ipcw(y_train, y_test, surv, t) == pytest.approx(np.mean(terms))

    # Changing only the train censoring changes the weights and the values.
    y_train_uncensored = make_structured_target(np.ones_like(tr_event), tr_time)
    assert uno_c(y_train_uncensored, y_test, te_risk, tau) != pytest.approx(num / den)
    assert brier_ipcw(y_train_uncensored, y_test, surv, t) != pytest.approx(
        np.mean(terms)
    )


def test_uno_c_without_censoring_equals_harrell() -> None:
    rng = np.random.default_rng(4)
    time = rng.exponential(500.0, size=80)
    risk = rng.normal(size=80) - time / 500.0
    y = make_structured_target(np.ones(80, dtype=int), time)
    # No censoring in train: G = 1, so Uno's C without truncation is Harrell's.
    assert uno_c(y, y, risk, tau=None) == pytest.approx(concordance(y, risk))


def test_brier_perfect_model_is_zero() -> None:
    tr_time, tr_event, _ = _continuous_sample(200, seed=31)
    te_time, te_event, _ = _continuous_sample(80, seed=32)
    keep = te_time < tr_time.max()
    y_train = make_structured_target(tr_event, tr_time)
    y_test = make_structured_target(te_event[keep], te_time[keep])
    times = np.quantile(te_time[keep], [0.2, 0.4, 0.6, 0.8])

    # The perfect model knows who is still event-free at each horizon.
    perfect = (te_time[keep][:, None] > times[None, :]).astype(float)
    for k, t in enumerate(times):
        assert brier_ipcw(y_train, y_test, perfect[:, k], t) == 0.0
    assert integrated_brier(y_train, y_test, perfect, times) == 0.0

    # A useless constant 0.5 has BS = 0.25 · (weighted share of informative
    # patients), strictly above 0.
    half = np.full(perfect.shape, 0.5)
    assert integrated_brier(y_train, y_test, half, times) > 0.0


def test_integrated_brier_is_trapezoidal_mean() -> None:
    tr_time, tr_event, _ = _continuous_sample(200, seed=41)
    te_time, te_event, risk = _continuous_sample(80, seed=42)
    keep = te_time < tr_time.max()
    y_train = make_structured_target(tr_event, tr_time)
    y_test = make_structured_target(te_event[keep], te_time[keep])
    times = np.quantile(te_time[keep], [0.1, 0.3, 0.5, 0.7])
    surv = np.exp(-np.outer(np.exp(0.5 * risk[keep]), times) / 1500.0)
    bs = np.array(
        [brier_ipcw(y_train, y_test, surv[:, k], t) for k, t in enumerate(times)]
    )
    expected = np.trapezoid(bs, times) / (times[-1] - times[0])
    assert integrated_brier(y_train, y_test, surv, times) == pytest.approx(expected)
    with pytest.raises(ValueError, match="strictly increasing"):
        integrated_brier(y_train, y_test, surv, times[::-1])
    with pytest.raises(ValueError, match=r"inside \[0, 1\]"):
        brier_ipcw(y_train, y_test, surv[:, 0] + 1.0, times[0])


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _exponential_cohort(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cohort with a known exponential model; returns (y, hazard)."""
    rng = np.random.default_rng(seed)
    hazard = np.exp(0.8 * rng.normal(size=n)) / 1500.0
    t_event = rng.exponential(1.0 / hazard)
    t_cens = rng.uniform(300.0, 3000.0, size=n)
    y = make_structured_target(t_event <= t_cens, np.minimum(t_event, t_cens))
    return y, hazard


def test_calibration_without_censoring_matches_logistic() -> None:
    # No censoring before t: pseudo-observations are the 0/1 outcomes, so the
    # intercept and slope are those of ordinary logistic recalibration.
    rng = np.random.default_rng(8)
    n, t = 400, 1000.0
    pred_risk = special.expit(rng.normal(-0.2, 1.0, size=n))
    outcome = rng.random(n) < special.expit(0.3 + 0.7 * special.logit(pred_risk))
    time = np.where(outcome, rng.uniform(1.0, t, size=n), t + 500.0)
    y = make_structured_target(np.ones(n, dtype=int), time)
    table = calibration_at(t, 1.0 - pred_risk, y)

    lp = special.logit(pred_risk)
    slope_fit = sm.Logit(outcome.astype(float), sm.add_constant(lp)).fit(disp=0)
    offset_fit = sm.GLM(
        outcome.astype(float),
        np.ones((n, 1)),
        family=sm.families.Binomial(),
        offset=lp,
    ).fit()
    assert table.attrs["slope"] == pytest.approx(slope_fit.params[1], rel=1e-6)
    assert table.attrs["intercept"] == pytest.approx(offset_fit.params[0], rel=1e-6)
    assert table["n"].sum() == n
    assert table.attrs["obs_risk_km"] == pytest.approx(outcome.mean())


def test_calibration_table_matches_kaplan_meier() -> None:
    y, hazard = _exponential_cohort(500, seed=9)
    t = 1096.0
    surv = np.exp(-hazard * t)
    table = calibration_at(t, surv, y, n_bins=5)
    assert len(table) == 5 and list(table["n"]) == [100] * 5
    assert table["pred_risk"].is_monotonic_increasing

    order = np.argsort(1.0 - surv, kind="stable")
    for b, idx in enumerate(np.array_split(order, 5)):
        km_t, km_s, km_ci = kaplan_meier_estimator(
            y["event"][idx], y["time"][idx], conf_type="log-log"
        )
        k = np.searchsorted(km_t, t, side="right") - 1
        row = table.iloc[b]
        assert row["obs_risk"] == pytest.approx(1.0 - km_s[k])
        assert row["obs_low"] == pytest.approx(1.0 - km_ci[1, k])
        assert row["obs_high"] == pytest.approx(1.0 - km_ci[0, k])


def test_calibration_slope_and_intercept_known_cases() -> None:
    y, hazard = _exponential_cohort(2000, seed=10)
    t = 1096.0
    true_surv = np.exp(-hazard * t)
    calibrated = calibration_at(t, true_surv, y).attrs
    assert abs(calibrated["intercept"]) < 0.2
    assert abs(calibrated["slope"] - 1.0) < 0.2

    # Predictions twice as extreme on the logit scale: slope about 1/2.
    extreme_risk = special.expit(2.0 * special.logit(1.0 - true_surv))
    extreme = calibration_at(t, 1.0 - extreme_risk, y).attrs
    assert extreme["slope"] == pytest.approx(0.5, abs=0.1)

    # Risk underestimated everywhere: positive calibration intercept.
    low_risk = special.expit(special.logit(1.0 - true_surv) - 1.0)
    assert calibration_at(t, 1.0 - low_risk, y).attrs["intercept"] > 0.7


def test_calibration_rejects_bad_horizon() -> None:
    y, hazard = _exponential_cohort(100, seed=12)
    with pytest.raises(ValueError, match="t must lie"):
        calibration_at(float(y["time"].max()) + 1.0, np.exp(-hazard), y)
