"""Tests for the inference toolkit (synthetic numbers only).

Pins :mod:`tfm.evaluation.statistical`: the corrected resampled t
(ADR-0024), the decision rules and the H1 reading table (ADR-0025), Holm,
the mask randomization test and the paired bootstrap of C_w.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from tfm.evaluation.metrics import within_fold_concordance
from tfm.evaluation.statistical import (
    H1_LABELS,
    CorrectedT,
    classify_h1,
    corrected_resampled_t,
    holm,
    noninferiority,
    paired_bootstrap_cw,
    randomization_p,
    tost,
    upper_bound,
)

# Student t quantiles with 4 degrees of freedom (tables: 2.776 and 2.132).
T975_DF4 = 2.7764451051977934
T95_DF4 = 2.1318467863266495


def _ct(estimate: float, se: float, df: int = 24) -> CorrectedT:
    """A CorrectedT with given estimate and se (intervals from the t)."""
    h90 = stats.t.ppf(0.95, df) * se
    h95 = stats.t.ppf(0.975, df) * se
    return CorrectedT(
        estimate=estimate,
        se=se,
        df=df,
        ci90=(estimate - h90, estimate + h90),
        ci95=(estimate - h95, estimate + h95),
        p_two_sided=float(2 * stats.t.sf(abs(estimate) / se, df)),
    )


# ---------------------------------------------------------------------------
# Corrected resampled t
# ---------------------------------------------------------------------------


def test_corrected_t_known_case() -> None:
    # d̄ = 0.03, s² = 2.5e-4, Var = (1/5 + 1/4) · 2.5e-4 = 1.125e-4.
    ct = corrected_resampled_t([0.01, 0.02, 0.03, 0.04, 0.05], n_train=4, n_test=1)
    se = np.sqrt(1.125e-4)
    assert ct.estimate == pytest.approx(0.03)
    assert ct.se == pytest.approx(se)
    assert ct.df == 4
    assert ct.ci95 == pytest.approx((0.03 - T975_DF4 * se, 0.03 + T975_DF4 * se))
    assert ct.ci90 == pytest.approx((0.03 - T95_DF4 * se, 0.03 + T95_DF4 * se))
    # t = 0.03 / se = 2√2; two-sided p with 4 df.
    assert ct.estimate / ct.se == pytest.approx(2 * np.sqrt(2))
    assert ct.p_two_sided == pytest.approx(0.04742065558431959)


def test_corrected_t_reduces_to_one_sample_t() -> None:
    d = np.random.default_rng(0).normal(0.01, 0.03, size=25)
    ct = corrected_resampled_t(d, n_train=271, n_test=0)
    ref = stats.ttest_1samp(d, 0.0)
    assert ct.p_two_sided == pytest.approx(ref.pvalue)
    assert ct.ci95 == pytest.approx(tuple(ref.confidence_interval(0.95)))


def test_corrected_t_inflates_naive_se() -> None:
    d = np.random.default_rng(1).normal(0.0, 0.02, size=25)
    ct = corrected_resampled_t(d, n_train=271.2, n_test=67.8)
    naive_se = d.std(ddof=1) / np.sqrt(25)
    ratio = np.sqrt((1 / 25 + 67.8 / 271.2) / (1 / 25))
    assert ct.se == pytest.approx(naive_se * ratio)
    assert ct.se / naive_se > 2.6  # the n_test/n_train term dominates


def test_corrected_t_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        corrected_resampled_t([0.1], 271, 68)
    with pytest.raises(ValueError, match="finite"):
        corrected_resampled_t([0.1, np.nan], 271, 68)
    with pytest.raises(ValueError, match="n_train"):
        corrected_resampled_t([0.1, 0.2], 0, 68)


def test_corrected_t_constant_differences() -> None:
    ct = corrected_resampled_t([0.0] * 5, 271, 68)
    assert ct.se == 0.0 and ct.ci95 == (0.0, 0.0) and ct.p_two_sided == 1.0
    assert tost(ct, 0.03) == (0.0, True)


# ---------------------------------------------------------------------------
# Decision rules
# ---------------------------------------------------------------------------


def test_tost_known_cases() -> None:
    # Centred and precise: equivalence.
    p, eq = tost(_ct(0.0, 0.005), 0.03)
    assert eq and p == pytest.approx(stats.t.sf(6.0, 24))
    # Centred but imprecise: not equivalent.
    p, eq = tost(_ct(0.0, 0.03), 0.03)
    assert not eq and p == pytest.approx(stats.t.sf(1.0, 24))
    # Close to the upper margin: the upper one-sided test decides.
    p, eq = tost(_ct(0.025, 0.005), 0.03)
    assert not eq and p == pytest.approx(stats.t.sf(1.0, 24))
    # Symmetric case below.
    assert tost(_ct(-0.025, 0.005), 0.03)[0] == pytest.approx(p)
    with pytest.raises(ValueError, match="margin"):
        tost(_ct(0.0, 0.01), 0.0)


def test_tost_matches_ci90_inside_margin() -> None:
    rng = np.random.default_rng(2)
    for _ in range(300):
        d = rng.normal(rng.uniform(-0.04, 0.04), rng.uniform(0.002, 0.03), 25)
        ct = corrected_resampled_t(d, 271, 68)
        for m in (0.02, 0.03):
            inside = -m < ct.ci90[0] and ct.ci90[1] < m
            assert tost(ct, m)[1] == inside


def test_noninferiority_known_cases() -> None:
    # Δ = −0.01, se = 0.01, m = 0.03: t = 2 > t_.95,24, non-inferior.
    p, ok = noninferiority(_ct(-0.01, 0.01), 0.03)
    assert ok and p == pytest.approx(stats.t.sf(2.0, 24))
    # Δ = −0.02: t = 1, not shown.
    p, ok = noninferiority(_ct(-0.02, 0.01), 0.03)
    assert not ok and p == pytest.approx(stats.t.sf(1.0, 24))
    # A clearly better arm is non-inferior.
    assert noninferiority(_ct(0.05, 0.01), 0.03)[1]
    # Equivalent to the 90% CI lower limit lying above −m.
    rng = np.random.default_rng(3)
    for _ in range(300):
        d = rng.normal(rng.uniform(-0.06, 0.02), rng.uniform(0.002, 0.04), 25)
        ct = corrected_resampled_t(d, 271, 68)
        assert noninferiority(ct, 0.03)[1] == (ct.ci90[0] > -0.03)


def test_upper_bound_equals_ci90_upper() -> None:
    ct = corrected_resampled_t([0.01, -0.02, 0.03, 0.0, 0.015, -0.005], 271, 68)
    assert upper_bound(ct) == pytest.approx(ct.ci90[1])
    assert upper_bound(ct, 0.975) == pytest.approx(ct.ci95[1])


def _h1_rows(
    ci90: tuple[float, float], ci95: tuple[float, float], m: float
) -> list[bool]:
    """The six rows of ADR-0025 item 3, written independently."""
    in90 = -m < ci90[0] and ci90[1] < m
    return [
        ci95[0] > m,
        ci95[0] > 0 and in90,
        ci95[0] > 0,
        in90 and ci95[0] <= 0 <= ci95[1],
        ci95[1] < 0,
        True,
    ]


def test_decision_table_covers_all_cases() -> None:
    m = 0.03
    # Grid of nested interval pairs, with bounds landing exactly on 0 and ±m.
    centers = np.round(np.linspace(-0.09, 0.09, 37), 6)
    half90 = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.045, 0.06]
    stretch = [1.0, 1.2, 1.5, 2.0]
    seen: set[str] = set()
    for c, h, s in itertools.product(centers, half90, stretch):
        ci90 = (float(c - h), float(c + h))
        ci95 = (float(c - h * s), float(c + h * s))
        label = classify_h1(ci90, ci95, m)
        rows = _h1_rows(ci90, ci95, m)
        assert label in H1_LABELS
        assert label == H1_LABELS[rows.index(True)]
        seen.add(label)
    # Bounds exactly on the thresholds (strict vs non-strict comparisons).
    edge_cases = [
        ((0.035, 0.04), (0.03, 0.045)),
        ((0.0, 0.02), (0.0, 0.025)),
        ((-0.01, 0.03), (-0.02, 0.04)),
        ((-0.02, 0.0), (-0.025, 0.0)),
    ]
    for ci90, ci95 in edge_cases:
        rows = _h1_rows(ci90, ci95, m)
        assert classify_h1(ci90, ci95, m) == H1_LABELS[rows.index(True)]
    assert seen == set(H1_LABELS)


def test_classify_h1_hand_cases() -> None:
    m = 0.03
    assert classify_h1((0.04, 0.06), (0.035, 0.065), m) == "relevant_benefit"
    assert classify_h1((0.005, 0.02), (0.001, 0.025), m) == "benefit_below_margin"
    assert classify_h1((0.01, 0.05), (0.005, 0.06), m) == (
        "benefit_uncertain_relevance"
    )
    assert classify_h1((-0.01, 0.01), (-0.015, 0.015), m) == "equivalent"
    assert classify_h1((-0.05, -0.02), (-0.06, -0.01), m) == "harm"
    assert classify_h1((-0.04, 0.02), (-0.05, 0.03), m) == "inconclusive"
    # A harmful but small effect is "harm", as the table is read top-down.
    assert classify_h1((-0.02, -0.01), (-0.025, -0.005), m) == "harm"


def test_classify_h1_rejects_bad_intervals() -> None:
    with pytest.raises(ValueError, match="nested"):
        classify_h1((-0.02, 0.02), (-0.01, 0.01), 0.03)
    with pytest.raises(ValueError, match="low, high"):
        classify_h1((0.02, -0.02), (-0.03, 0.03), 0.03)
    with pytest.raises(ValueError, match="margin"):
        classify_h1((-0.01, 0.01), (-0.02, 0.02), -0.03)


# ---------------------------------------------------------------------------
# Holm and the randomization test
# ---------------------------------------------------------------------------


def test_holm_known_case() -> None:
    # Sorted: 0.01·3 = 0.03, 0.03·2 = 0.06, 0.04·1 → max(0.06, 0.04) = 0.06.
    adjusted = holm({"H2": 0.01, "H4": 0.04, "H5": 0.03})
    assert list(adjusted) == ["H2", "H4", "H5"]
    assert adjusted == pytest.approx({"H2": 0.03, "H4": 0.06, "H5": 0.06})
    assert holm({"a": 0.6, "b": 0.7}) == pytest.approx({"a": 1.0, "b": 1.0})
    assert holm({}) == {}

    p = np.random.default_rng(4).uniform(0, 0.2, size=7)
    ref = multipletests(p, method="holm")[1]
    got = holm({f"h{i}": v for i, v in enumerate(p)})
    assert list(got.values()) == pytest.approx(list(ref))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        holm({"a": 1.2})


def test_randomization_p_minimum() -> None:
    controls = np.linspace(0.60, 0.65, 30)
    assert randomization_p(0.70, controls) == pytest.approx(1 / 31)
    assert randomization_p(0.70, np.full(999, 0.6)) == pytest.approx(0.001)
    # Every control at least as good: p = 1.
    assert randomization_p(0.55, controls) == 1.0
    # Ties count against the expert mask.
    assert randomization_p(0.60, controls) == 1.0
    assert randomization_p(0.65, controls) == pytest.approx(2 / 31)
    with pytest.raises(ValueError, match="at least one"):
        randomization_p(0.7, [])


@pytest.mark.parametrize("n_controls", [19, 30, 99])
def test_permutation_type1_error(n_controls: int) -> None:
    # Under the null the expert statistic is exchangeable with the controls,
    # so P(p <= α) = floor(α (R+1)) / (R+1) <= α.
    rng = np.random.default_rng(n_controls)
    n_sim = 20_000
    draws = rng.normal(size=(n_sim, n_controls + 1))
    pvals = np.array([randomization_p(row[0], row[1:]) for row in draws])
    alpha = 0.05
    exact = np.floor(alpha * (n_controls + 1)) / (n_controls + 1)
    rate = float(np.mean(pvals <= alpha))
    tol = 4 * np.sqrt(exact * (1 - exact) / n_sim)
    assert rate == pytest.approx(exact, abs=tol)
    assert rate <= alpha + tol
    # p is uniform on {1, …, R+1} / (R+1).
    counts = np.bincount(np.rint(pvals * (n_controls + 1)).astype(int))[1:]
    assert counts.size == n_controls + 1
    chi2 = stats.chisquare(counts)
    assert chi2.pvalue > 1e-3


# ---------------------------------------------------------------------------
# Paired bootstrap of C_w
# ---------------------------------------------------------------------------


def _three_folds(seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    n = 45
    time = rng.integers(1, 25, size=n).astype(float)
    event = (rng.random(n) < 0.5).astype(int)
    folds = np.repeat(np.array(["r1f0", "r1f1", "r2f0"]), 15)
    signal = -time / 10 + rng.normal(scale=0.8, size=n)
    risk_a = np.round(signal, 1)
    risk_b = np.round(signal[None, :] + rng.normal(scale=1.0, size=(3, n)), 1)
    return time, event, folds, risk_a, risk_b


def test_paired_bootstrap_matches_bruteforce() -> None:
    time, event, folds, risk_a, risk_b = _three_folds(seed=5)
    seed, n_boot = 17, 25
    res = paired_bootstrap_cw(
        time, event, risk_a, risk_b, folds, seed=seed, n_boot=n_boot
    )
    # Point estimate: C_w of A minus the mean of the comparators' C_w.
    cw_a = within_fold_concordance(time, event, risk_a, folds)
    cw_b = np.mean([within_fold_concordance(time, event, r, folds) for r in risk_b])
    assert res.cw_a == pytest.approx(cw_a)
    assert res.cw_b == pytest.approx(cw_b)
    assert res.estimate == pytest.approx(cw_a - cw_b)

    # Each replicate equals C_w recomputed on the resampled patients, drawn
    # with the same generator, fold by fold in sorted label order.
    rng = np.random.default_rng(seed)
    labels = np.unique(folds)
    draws = {
        lab: rng.multinomial(15, np.full(15, 1 / 15), size=n_boot) for lab in labels
    }
    expected = []
    for b in range(n_boot):
        idx = np.concatenate(
            [np.repeat(np.flatnonzero(folds == lab), draws[lab][b]) for lab in labels]
        )
        a = within_fold_concordance(time[idx], event[idx], risk_a[idx], folds[idx])
        c = np.mean(
            [
                within_fold_concordance(time[idx], event[idx], r[idx], folds[idx])
                for r in risk_b
            ]
        )
        expected.append(a - c)
    assert res.n_boot == n_boot
    assert res.replicates == pytest.approx(np.array(expected))
    assert res.ci[0] <= np.median(expected) <= res.ci[1]


def test_paired_bootstrap_identical_arms_is_zero() -> None:
    time, event, folds, risk_a, _ = _three_folds(seed=6)
    res = paired_bootstrap_cw(time, event, risk_a, risk_a, folds, seed=1, n_boot=200)
    assert res.estimate == 0.0
    assert res.ci == (0.0, 0.0)
    assert np.all(res.replicates == 0.0)


def test_paired_bootstrap_reproducible_and_seeded() -> None:
    time, event, folds, risk_a, risk_b = _three_folds(seed=7)
    a = paired_bootstrap_cw(time, event, risk_a, risk_b, folds, seed=3, n_boot=300)
    b = paired_bootstrap_cw(time, event, risk_a, risk_b, folds, seed=3, n_boot=300)
    c = paired_bootstrap_cw(time, event, risk_a, risk_b, folds, seed=4, n_boot=300)
    assert np.array_equal(a.replicates, b.replicates) and a.ci == b.ci
    assert not np.array_equal(a.replicates, c.replicates)
    assert a.estimate == c.estimate
    assert -1.0 <= a.rho <= 1.0
    with pytest.raises(ValueError, match="risk_b"):
        paired_bootstrap_cw(
            time, event, risk_a, risk_b[:, :-1], folds, seed=3, n_boot=10
        )
