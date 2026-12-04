"""Tests of the in-house Cox ridge solver (``CoxRidgeProblem``).

The head of every representation arm (``pca_cox``, ``pc1_cox``, the autoencoders)
minimizes −ℓ + ½α‖β‖² (Breslow ties) by Newton's method instead of
scikit-survival's ``CoxPHSurvivalAnalysis``, which took 7–210 s per fit at
~600 inputs. The optimum is the same, so the tests check it three ways:
against scikit-survival where that converges, against a brute-force
gradient written from the definition (the KKT condition), and between the
single and the warm-started path fits.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis

from tfm.evaluation.metrics import make_structured_target
from tfm.models.baselines import (
    WARNING_KINDS,
    CoxRidgeProblem,
    fit_cox_ridge,
    fit_cox_ridge_path,
    ridge_heads,
    standardize_on_train,
)

FloatArray = npt.NDArray[np.float64]


def _data(
    seed: int, n: int, p: int, *, ties: bool = True
) -> tuple[FloatArray, npt.NDArray[np.bool_], FloatArray]:
    """Correlated inputs with a signal in three of them; ``ties`` rounds the
    times to 30-day steps, so many events share a time (Breslow matters)."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n, 5))
    z = factors @ rng.normal(size=(5, p)) * 0.5 + rng.normal(size=(n, p))
    lp = z[:, :3] @ np.array([0.6, -0.5, 0.4])
    t_event = rng.exponential(np.exp(-lp)) * 800.0 + 1.0
    t_censor = rng.uniform(200.0, 2500.0, n)
    time = np.minimum(t_event, t_censor)
    if ties:
        time = np.round(time / 30.0) * 30.0 + 30.0
    return z, t_event <= t_censor, time


def _brute_gradient(
    z_std: FloatArray,
    event: npt.NDArray[np.bool_],
    time: FloatArray,
    beta: FloatArray,
    alpha: float,
) -> FloatArray:
    """∇(−ℓ + ½α‖β‖²) from the definition: one risk set per event, Breslow."""
    eta = z_std @ beta
    gradient = alpha * beta.copy()
    for i in np.flatnonzero(event):
        risk = time >= time[i]
        weight = np.exp(eta[risk] - eta[risk].max())
        gradient -= z_std[i] - (weight @ z_std[risk]) / weight.sum()
    return gradient


@pytest.mark.parametrize(("n", "p"), [(80, 10), (50, 90)])
def test_cox_ridge_matches_sksurv(n: int, p: int) -> None:
    """Coefficients and risks of scikit-survival, with fewer and with more
    inputs than patients (the second case is solved in the row space).

    scikit-survival runs with a tighter tolerance than its default: by
    default it stops at a 1e-9 relative change of its loss, which at α = 0.03
    with p > n leaves its gradient at ~5e-9 and its coefficients 3e-8 from
    the optimum (measured on this case; the new solver's gradient is 3e-13).
    Converged, the two agree to 1e-10."""
    z, event, time = _data(1, n, p)
    y = make_structured_target(event, time)
    scaler = StandardScaler().fit(z)
    z_new = np.random.default_rng(2).normal(size=(15, p))
    for alpha in (0.03, 1.0, 100.0):
        head = fit_cox_ridge(z, event, time, alpha)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cox = CoxPHSurvivalAnalysis(alpha=alpha, tol=1e-15, n_iter=1000).fit(
                scaler.transform(z), y
            )
        np.testing.assert_allclose(head.coef, cox.coef_, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(
            head.linear_predictor(z_new),
            cox.predict(scaler.transform(z_new)),
            rtol=0.0,
            atol=1e-10,
        )
        assert head.warnings.counts == {kind: 0 for kind in WARNING_KINDS}
        assert head.n_iter >= 1


def test_cox_ridge_kkt_hard_case() -> None:
    """At the smallest α of the grid with many more inputs than patients the
    optimum has a wide linear predictor; the gradient written from the
    definition still vanishes there, and nothing overflows."""
    z, event, time = _data(3, 60, 150)
    mean, scale = standardize_on_train(z)
    z_std = (z - mean) / scale
    for alpha in (0.01, 0.1):
        head = fit_cox_ridge(z, event, time, alpha)
        assert head.warnings.counts == {kind: 0 for kind in WARNING_KINDS}
        assert np.isfinite(head.coef).all()
        assert head.train_lp_max_abs > 10.0  # a genuinely wide predictor
        gradient = _brute_gradient(z_std, event, time, head.coef, alpha)
        assert np.max(np.abs(gradient)) < 1e-8
        # The solution lies in the row space of the inputs (minimum norm).
        projection = z_std.T @ np.linalg.lstsq(z_std.T, head.coef, rcond=None)[0]
        np.testing.assert_allclose(projection, head.coef, atol=1e-8)


def test_cox_ridge_wide_inputs_stay_finite() -> None:
    """Inputs ×50 before standardization change nothing (the head z-scores
    them), and a predictor spread over hundreds of units on raw risk sets
    would overflow exp(): the log-space risk sets keep every quantity finite."""
    z, event, time = _data(4, 40, 100)
    base = fit_cox_ridge(z, event, time, 0.01)
    scaled = fit_cox_ridge(z * 50.0, event, time, 0.01)
    np.testing.assert_allclose(scaled.coef, base.coef, atol=1e-8)
    problem = CoxRidgeProblem(
        (z - z.mean(0)) / z.std(0) * 40.0, event, time
    )  # deliberately wide design
    theta = np.full(problem.dim, 3.0)
    value, gradient, hessian = problem.derivatives(theta, 0.01)
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()
    assert np.isfinite(hessian).all()


def test_cox_ridge_path_equals_single_fits() -> None:
    """The warm-started path gives every α the fit of a cold start, in the
    order the α were given."""
    z, event, time = _data(5, 70, 120)
    alphas = [3.0, 0.01, 300.0, 0.3]
    path = fit_cox_ridge_path(z, event, time, alphas)
    assert [fit.alpha for fit in path] == alphas
    for alpha, fit in zip(alphas, path, strict=True):
        single = fit_cox_ridge(z, event, time, alpha)
        np.testing.assert_allclose(fit.coef, single.coef, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(
            fit.cum_baseline_hazard, single.cum_baseline_hazard, rtol=1e-8
        )
    heads = ridge_heads(z, event, time, alphas)
    for fit, head in zip(path, heads, strict=True):
        assert head is not None
        np.testing.assert_array_equal(fit.coef, head.coef)


def test_cox_ridge_nonconvergence_warns_and_is_recorded() -> None:
    """An iteration cap that is too small warns, and the head records it."""
    z, event, time = _data(6, 60, 150)
    mean, scale = standardize_on_train(z)
    problem = CoxRidgeProblem((z - mean) / scale, event, time)
    with pytest.warns(ConvergenceWarning, match="no convergence"):
        _, n_iter, converged = problem.solve(0.01, max_iter=1)
    assert (n_iter, converged) == (1, False)
    theta, _, converged = problem.solve(0.01)
    assert converged
    assert problem.coefficients(theta).shape == (150,)


def test_cox_ridge_bad_inputs() -> None:
    """No event, a non-positive α, NaN and misaligned inputs are refused;
    the tuning helper turns a failing fit into ``None``."""
    z, event, time = _data(7, 30, 5)
    with pytest.raises(ValueError, match="at least one event"):
        fit_cox_ridge(z, np.zeros(30, dtype=bool), time, 1.0)
    for alpha in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            fit_cox_ridge(z, event, time, alpha)
    with pytest.raises(ValueError, match="finite"):
        fit_cox_ridge(np.where(z > 1.5, np.nan, z), event, time, 1.0)
    with pytest.raises(ValueError, match="same patients"):
        fit_cox_ridge(z[:-1], event, time, 1.0)
    assert ridge_heads(z, np.zeros(30, dtype=bool), time, [1.0, 10.0]) == [
        None,
        None,
    ]
