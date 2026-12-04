"""Inference for the paired comparisons between arms.

Implements the statistical inference fixed by ADR-0024 (items 4 and 5) and
ADR-0025:

* :func:`corrected_resampled_t` — the primary interval. Over the J per-fold
  differences d_j (J = 25 in the 5 × 5 repeated CV),
  Var(d̄) = (1/J + n_test/n_train) · s_d² with J − 1 degrees of freedom: the
  corrected resampled t of Nadeau and Bengio (2003) in its form for repeated
  k-fold CV (Bouckaert and Frank 2004). The n_test/n_train term compensates
  for the overlap between training sets.
* :func:`tost`, :func:`noninferiority`, :func:`superiority` and
  :func:`upper_bound` — the decision rules of H1 (equivalence and
  superiority), H2 and H3 (non-inferiority) and the one-sided upper bound
  reported with H1.
* :func:`classify_h1` — the reading table of H1 (ADR-0025 item 3).
* :func:`holm` — Holm's step-down adjustment within a family (ADR-0025
  item 6).
* :func:`randomization_p` — the mask randomization test (ADR-0025 item 5).
* :func:`paired_bootstrap_cw` — the paired bootstrap of C_w, a comparison
  only: it measures the uncertainty of evaluating fixed models, not that of
  training them (ADR-0024 item 5).

d_j is computed per outer fold with Harrell's C on that fold's test set and
d̄ is their unweighted mean; C_w is reported separately as each arm's
performance. This module only takes numbers:
it never reads predictions or labels from disk.

References:
    Nadeau C, Bengio Y (2003). Inference for the generalization error.
    Machine Learning 52:239–281.
    Bouckaert RR, Frank E (2004). Evaluating the replicability of
    significance tests for comparing learning algorithms. PAKDD 2004,
    LNCS 3056:3–12.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from tfm.evaluation.metrics import (
    TIED_TOL,
    FloatArray,
    _survival_inputs,
    comparable_pairs,
    pair_concordance,
)

#: Significance level of every contrast (ADR-0025 items 2 and 6).
ALPHA: float = 0.05
#: Bootstrap replicates of the paired comparison (ADR-0024 item 5).
N_BOOT: int = 2000

#: Labels of :func:`classify_h1`, in the top-down order of ADR-0025 item 3.
H1_LABELS: tuple[str, ...] = (
    "relevant_benefit",
    "benefit_below_margin",
    "benefit_uncertain_relevance",
    "equivalent",
    "harm",
    "inconclusive",
)

Interval = tuple[float, float]


@dataclass(frozen=True)
class CorrectedT:
    """Result of the corrected resampled t over per-fold differences.

    Attributes:
        estimate: d̄, the unweighted mean of the per-fold differences.
        se: √((1/J + n_test/n_train) · s_d²).
        df: Degrees of freedom, J − 1.
        ci90: Two-sided 90% interval (its bounds are the one-sided 95%
            bounds used by the equivalence and non-inferiority rules).
        ci95: Two-sided 95% interval.
        p_two_sided: Two-sided p-value of H0: Δ = 0.
    """

    estimate: float
    se: float
    df: int
    ci90: Interval
    ci95: Interval
    p_two_sided: float


def _t_sf(numerator: float, se: float, df: int) -> float:
    """P(T_df ≥ numerator / se), with the limit taken when se = 0.

    With se = 0 (all d_j equal) the statistic is ±∞ and the p-value is 0 or
    1; a zero numerator gives 1, so a null on the boundary is never rejected.
    """
    if se > 0.0:
        return float(stats.t.sf(numerator / se, df))
    return 0.0 if numerator > 0.0 else 1.0


def _check_margin(margin: float) -> None:
    if not (np.isfinite(margin) and margin > 0.0):
        raise ValueError(f"margin must be a positive number, got {margin}.")


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}.")


def corrected_resampled_t(
    d: npt.ArrayLike, n_train: float, n_test: float
) -> CorrectedT:
    """Corrected resampled t over J per-fold differences (ADR-0024 item 4).

    d̄ = (1/J) Σ_j d_j, Var(d̄) = (1/J + n_test/n_train) · s_d², where s_d² is
    the sample variance of the d_j (ddof = 1), and the intervals use the t
    distribution with J − 1 degrees of freedom (Nadeau and Bengio 2003;
    Bouckaert and Frank 2004). With ``n_test = 0`` it is the ordinary
    one-sample t-test.

    Args:
        d: Per-fold differences d_j, e.g. C_j(expert) − mean_r C_j(control r)
            for the J = 25 outer evaluations.
        n_train: Train size of an outer fold (the mean over folds when they
            differ, about 271).
        n_test: Test size of an outer fold (about 68).

    Returns:
        A :class:`CorrectedT`.

    Raises:
        ValueError: If fewer than two differences are given, any is
            non-finite, ``n_train`` is not positive or ``n_test`` is
            negative.
    """
    diffs = np.asarray(d, dtype=np.float64).ravel()
    if diffs.size < 2:
        raise ValueError(f"need at least 2 differences, got {diffs.size}.")
    if not np.isfinite(diffs).all():
        raise ValueError("differences must be finite.")
    if not (n_train > 0 and n_test >= 0):
        raise ValueError(f"need n_train > 0 and n_test >= 0, got {n_train}, {n_test}.")
    j = diffs.size
    df = j - 1
    estimate = float(diffs.mean())
    s2 = float(diffs.var(ddof=1))
    se = float(np.sqrt((1.0 / j + n_test / n_train) * s2))

    def interval(level: float) -> Interval:
        half = float(stats.t.ppf(0.5 + level / 2.0, df)) * se
        return (estimate - half, estimate + half)

    p_two_sided = min(1.0, 2.0 * _t_sf(abs(estimate), se, df))
    return CorrectedT(
        estimate=estimate,
        se=se,
        df=df,
        ci90=interval(0.90),
        ci95=interval(0.95),
        p_two_sided=p_two_sided,
    )


def tost(ct: CorrectedT, margin: float, alpha: float = ALPHA) -> tuple[float, bool]:
    """Two one-sided tests of equivalence, H0: |Δ| ≥ m (ADR-0025 item 2).

    The p-value is the larger of the two one-sided p-values (H0: Δ ≤ −m and
    H0: Δ ≥ m). Equivalence is concluded when ``p < alpha``, which is the
    same as the (1 − 2·alpha) interval (the 90% CI at alpha = 0.05) lying
    inside the open interval (−m, m).

    Args:
        ct: Output of :func:`corrected_resampled_t`.
        margin: Equivalence margin m > 0 (0.03, and 0.02 as secondary).
        alpha: Level of each one-sided test.

    Returns:
        ``(p, equivalent)``.
    """
    _check_margin(margin)
    _check_alpha(alpha)
    p_lower = _t_sf(ct.estimate + margin, ct.se, ct.df)
    p_upper = _t_sf(margin - ct.estimate, ct.se, ct.df)
    p = max(p_lower, p_upper)
    return p, p < alpha


def noninferiority(
    ct: CorrectedT, margin: float, alpha: float = ALPHA
) -> tuple[float, bool]:
    """One-sided non-inferiority test, H0: Δ ≤ −m (ADR-0025 item 2).

    Non-inferiority is concluded when ``p < alpha``, the same as the lower
    limit of the 90% CI (one-sided 95% bound at alpha = 0.05) lying above
    −m. Δ must be oriented so that positive favours the new arm (H3:
    TabPFN − logistic; H2: co-expression − expert).

    Args:
        ct: Output of :func:`corrected_resampled_t`.
        margin: Non-inferiority margin m > 0.
        alpha: One-sided level.

    Returns:
        ``(p, noninferior)``.
    """
    _check_margin(margin)
    _check_alpha(alpha)
    p = _t_sf(ct.estimate + margin, ct.se, ct.df)
    return p, p < alpha


def superiority(ct: CorrectedT, alpha: float = ALPHA) -> tuple[float, bool]:
    """Directional superiority, H0: Δ ≤ 0, read on the two-sided interval.

    The preregistered rule is "the 95% CI lies above 0" (ADR-0025 item 2).
    Its p-value is the two-sided p of H0: Δ = 0 when d̄ > 0 and 1 otherwise,
    the convention preregistered for H5; superiority is concluded when
    ``p < alpha``, which is the same as the lower limit of the (1 − alpha)
    two-sided interval lying above 0.

    Args:
        ct: Output of :func:`corrected_resampled_t`.
        alpha: Two-sided level (0.05: the 95% CI).

    Returns:
        ``(p, superior)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    p = ct.p_two_sided if ct.estimate > 0.0 else 1.0
    return p, p < alpha


def upper_bound(ct: CorrectedT, level: float = 0.95) -> float:
    """One-sided upper confidence bound of Δ (ADR-0025 item 4).

    d̄ + t_{level, J−1} · se: with the default level, how much biology adds at
    most (H1), equal to the upper limit of the two-sided 90% CI.

    Args:
        ct: Output of :func:`corrected_resampled_t`.
        level: One-sided confidence level.

    Returns:
        The upper bound.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}.")
    return ct.estimate + float(stats.t.ppf(level, ct.df)) * ct.se


def _check_interval(ci: Interval, name: str) -> tuple[float, float]:
    low, high = float(ci[0]), float(ci[1])
    if not (np.isfinite(low) and np.isfinite(high) and low <= high):
        raise ValueError(f"{name} must be a finite (low, high) pair, got {ci}.")
    return low, high


def classify_h1(ci90: Interval, ci95: Interval, margin: float) -> str:
    """Reading of H1 from its two intervals (ADR-0025 item 3).

    The rows are checked top-down and the first that holds gives the label;
    "inside ±m" means inside the open interval (−m, m), "above"/"below" are
    strict, and "includes 0" is low ≤ 0 ≤ high.

    1. ``relevant_benefit``: the 95% CI lies entirely above +m.
    2. ``benefit_below_margin``: the 95% CI lies above 0 and the 90% CI
       inside ±m.
    3. ``benefit_uncertain_relevance``: the 95% CI lies above 0 otherwise.
    4. ``equivalent``: the 90% CI lies inside ±m and the 95% CI includes 0.
    5. ``harm``: the 95% CI lies entirely below 0.
    6. ``inconclusive``: any other case.

    Args:
        ci90: Two-sided 90% interval of Δ_bio (``CorrectedT.ci90``).
        ci95: Two-sided 95% interval of Δ_bio (``CorrectedT.ci95``).
        margin: Margin m > 0.

    Returns:
        One of :data:`H1_LABELS`.

    Raises:
        ValueError: If an interval is not a finite (low ≤ high) pair, the 90%
            CI is not nested in the 95% CI, or the margin is not positive.
    """
    _check_margin(margin)
    lo90, hi90 = _check_interval(ci90, "ci90")
    lo95, hi95 = _check_interval(ci95, "ci95")
    if not (lo95 <= lo90 and hi90 <= hi95):
        raise ValueError("the 90% CI must be nested inside the 95% CI.")
    inside_margin_90 = -margin < lo90 and hi90 < margin
    if lo95 > margin:
        return "relevant_benefit"
    if lo95 > 0.0 and inside_margin_90:
        return "benefit_below_margin"
    if lo95 > 0.0:
        return "benefit_uncertain_relevance"
    if inside_margin_90 and lo95 <= 0.0 <= hi95:
        return "equivalent"
    if hi95 < 0.0:
        return "harm"
    return "inconclusive"


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values within one family (ADR-0025 item 6).

    With the m p-values sorted ascending, the adjusted value of the i-th is
    max_{k ≤ i} min(1, (m − k + 1) · p_(k)). Each hypothesis's own decision
    rule (ADR-0025 item 2) is then applied to its adjusted p-value; the
    intervals are reported unadjusted.

    Args:
        pvalues: Hypothesis name → unadjusted p-value, e.g.
            ``{"H2": …, "H4": …, "H5": …}``.

    Returns:
        Hypothesis name → adjusted p-value, in the input order.

    Raises:
        ValueError: If a p-value is not a number in ``[0, 1]``.
    """
    names = list(pvalues)
    p = np.array([float(pvalues[k]) for k in names], dtype=np.float64)
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ValueError("p-values must lie in [0, 1].")
    m = p.size
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return {name: float(adjusted[i]) for i, name in enumerate(names)}


def randomization_p(stat_expert: float, stats_control: npt.ArrayLike) -> float:
    """p-value of the mask randomization test (ADR-0025 item 5).

    p = (1 + #{r : stat_r ≥ stat_expert}) / (R + 1). Ties count against the
    expert mask, so the test is exact or conservative under exchangeability;
    the smallest attainable p is 1 / (R + 1) (1/31 with R = 30, 0.001 with
    R = 999).

    Args:
        stat_expert: Statistic of the expert mask (e.g. its mean C_w, or its
            mean stability residual in H4).
        stats_control: Statistic of each of the R control masks.

    Returns:
        The p-value in ``[1/(R+1), 1]``.

    Raises:
        ValueError: If there is no control or a statistic is non-finite.
    """
    controls = np.asarray(stats_control, dtype=np.float64).ravel()
    if controls.size == 0:
        raise ValueError("need at least one control statistic.")
    if not (np.isfinite(controls).all() and np.isfinite(stat_expert)):
        raise ValueError("statistics must be finite.")
    n_extreme = int(np.sum(controls >= stat_expert))
    return (1 + n_extreme) / (controls.size + 1)


@dataclass(frozen=True, eq=False)
class PairedBootstrap:
    """Paired bootstrap of the difference in C_w (comparison only).

    Attributes:
        estimate: C_w(A) − mean_r C_w(B_r) on the original sample.
        cw_a: C_w of arm A.
        cw_b: Mean C_w of the comparator arms B_1 … B_R.
        ci: Percentile interval of the difference at ``level``.
        level: Confidence level of ``ci``.
        n_boot: Replicates kept (those with at least one comparable pair).
        replicates_a: C_w(A) in each kept replicate.
        replicates_b: Mean comparator C_w in each kept replicate.
    """

    estimate: float
    cw_a: float
    cw_b: float
    ci: Interval
    level: float
    n_boot: int
    replicates_a: FloatArray
    replicates_b: FloatArray

    @property
    def replicates(self) -> FloatArray:
        """Bootstrap replicates of the difference."""
        return np.asarray(self.replicates_a - self.replicates_b, dtype=np.float64)

    @property
    def rho(self) -> float:
        """Correlation between the two arms' C_w over replicates (the ρ of
        the expected-power calculation)."""
        return float(np.corrcoef(self.replicates_a, self.replicates_b)[0, 1])


def paired_bootstrap_cw(
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    risk_a: npt.ArrayLike,
    risk_b: npt.ArrayLike,
    fold_ids: npt.ArrayLike,
    *,
    seed: int,
    n_boot: int = N_BOOT,
    level: float = 0.95,
    tied_tol: float = TIED_TOL,
) -> PairedBootstrap:
    """Paired, fold-stratified bootstrap of C_w(A) − mean_r C_w(B_r).

    Each replicate resamples patients with replacement **within each fold**
    (independently per fold label), keeps every arm's prediction for the
    resampled patients (paired), and recomputes C_w for arm A and for each of
    the R comparator arms, then averages the R values. Two copies of the same
    patient never form a comparable pair. The interval is the percentile
    interval of the replicates (ADR-0024 item 5).

    Implementation: with multiplicities w (patients drawn per fold), the
    resampled counts are the quadratic forms wᵀ C w (concordant) and wᵀ P w
    (comparable) of the per-fold pair matrices of
    :func:`tfm.evaluation.metrics.pair_concordance` and
    :func:`tfm.evaluation.metrics.comparable_pairs`. The comparable count
    does not depend on the risk scores, so every arm shares the denominator
    and the mean of the R comparators' C_w equals the C_w built from their
    mean concordance matrix. This averages C-indices, never predictions.

    Args:
        time: Observed time of each prediction (all arms share rows).
        event: Event indicator of each prediction.
        risk_a: Risk of arm A (e.g. the expert mask), one per row.
        risk_b: Risk of the comparator: shape ``(n,)`` for one arm or
            ``(R, n)`` for R arms (e.g. the 30 permuted masks).
        fold_ids: Fold label of each row; with stacked repetitions use a
            ``(repetition, outer fold)`` code, so resampling stays inside
            each of the J folds.
        seed: Seed of ``numpy.random.default_rng`` (pass the config seed).
        n_boot: Number of replicates (B = 2,000, ADR-0024).
        level: Level of the percentile interval.
        tied_tol: Risks within this distance count as tied.

    Returns:
        A :class:`PairedBootstrap`.

    Raises:
        ValueError: If inputs are misaligned or non-finite, or no pair is
            comparable.
    """
    t, e, ra = _survival_inputs(time, event, risk_a)
    if t.size < 2:
        raise ValueError("need at least two predictions.")
    rb = np.asarray(risk_b, dtype=np.float64)
    if rb.ndim == 1:
        rb = rb[None, :]
    if rb.ndim != 2 or rb.shape[1] != t.shape[0] or rb.shape[0] == 0:
        raise ValueError(f"risk_b must have shape (n,) or (R, n) with n = {t.size}.")
    if not np.isfinite(rb).all():
        raise ValueError("risk_b must be finite.")
    folds = np.asarray(fold_ids)
    if folds.ndim != 1 or folds.shape != t.shape:
        raise ValueError(f"fold_ids must be 1-D with {t.shape[0]} entries.")
    if n_boot < 1 or not 0.0 < level < 1.0:
        raise ValueError("need n_boot >= 1 and level in (0, 1).")

    rng = np.random.default_rng(seed)
    _, codes = np.unique(folds, return_inverse=True)
    den = np.zeros(n_boot)
    num_a = np.zeros(n_boot)
    num_b = np.zeros(n_boot)
    point_den = point_a = point_b = 0.0
    for k in range(int(codes.max()) + 1):
        idx = np.flatnonzero(codes == k)
        n_k = idx.size
        comparable = comparable_pairs(t[idx], e[idx])
        p_mat = comparable.astype(np.float64)
        c_a = pair_concordance(ra[idx], comparable, tied_tol)
        c_b = np.zeros_like(p_mat)
        for r in range(rb.shape[0]):
            c_b += pair_concordance(rb[r, idx], comparable, tied_tol)
        c_b /= rb.shape[0]
        point_den += float(p_mat.sum())
        point_a += float(c_a.sum())
        point_b += float(c_b.sum())
        w = rng.multinomial(n_k, np.full(n_k, 1.0 / n_k), size=n_boot).astype(
            np.float64
        )
        den += np.einsum("bi,ij,bj->b", w, p_mat, w)
        num_a += np.einsum("bi,ij,bj->b", w, c_a, w)
        num_b += np.einsum("bi,ij,bj->b", w, c_b, w)
    if point_den == 0.0:
        raise ValueError("no comparable pair in any fold.")

    keep = den > 0
    rep_a = num_a[keep] / den[keep]
    rep_b = num_b[keep] / den[keep]
    diff = rep_a - rep_b
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(diff, [tail, 1.0 - tail])
    return PairedBootstrap(
        estimate=(point_a - point_b) / point_den,
        cw_a=point_a / point_den,
        cw_b=point_b / point_den,
        ci=(float(low), float(high)),
        level=level,
        n_boot=int(keep.sum()),
        replicates_a=rep_a,
        replicates_b=rep_b,
    )
