"""Tests of the stability analysis (H4): synthetic data only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfm.evaluation.stability import (
    activation_stability,
    fit_stability_unit,
    h4_test,
    load_unit,
    mask_level_p,
    nogueira_stability,
    save_unit,
    top_k_matrix,
    weight_stability,
)
from tfm.models.pathway_ae import PathwayAutoencoder
from tfm.training.representations import ConvergenceSettings

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location(
        "stability_script", ROOT / "scripts" / "09_stability.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------------------------
# Nogueira's Φ̂ and top-k sets.
# -----------------------------------------------------------------------------


def test_nogueira_identical_is_1() -> None:
    row = np.zeros(576, dtype=bool)
    row[[3, 17, 40, 99, 500]] = True
    assert nogueira_stability(np.tile(row, (10, 1))) == pytest.approx(1.0)
    # Disjoint sets of equal size: below 0, as the index is chance-corrected.
    disjoint = np.zeros((2, 10), dtype=bool)
    disjoint[0, :5] = True
    disjoint[1, 5:] = True
    assert nogueira_stability(disjoint) < 0
    # Random sets of 20 out of 576: about 0 on average.
    rng = np.random.default_rng(0)
    values = []
    for _ in range(200):
        Z = np.zeros((10, 576), dtype=bool)
        for r in range(10):
            Z[r, rng.choice(576, 20, replace=False)] = True
        values.append(nogueira_stability(Z))
    assert abs(float(np.mean(values))) < 0.01


def test_nogueira_hand_case() -> None:
    # d = 4, L = 2: {0, 1} and {0, 2}. p = (1, .5, .5, 0), k = 2.
    Z = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=bool)
    s2 = 2 / 1 * np.array([0, 0.25, 0.25, 0])
    expected = 1 - s2.mean() / (0.5 * 0.5)
    assert nogueira_stability(Z) == pytest.approx(expected)


def test_top_k_matrix_positive_and_ties() -> None:
    scores = np.array([[0.0, 3.0, 3.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0, np.nan]])
    top = top_k_matrix(scores, 2)
    assert top[0].tolist() == [False, True, True, False, False]
    # Only one positive score: a set of one (never zeros or NaN).
    assert top[1].tolist() == [False, False, False, True, False]
    ties = top_k_matrix(np.array([[1.0, 1.0, 1.0]]), 2)
    assert ties[0].tolist() == [True, True, False]


# -----------------------------------------------------------------------------
# Node stability.
# -----------------------------------------------------------------------------


def test_node_stability_sign_invariant() -> None:
    rng = np.random.default_rng(1)
    S, n, K = 4, 30, 6
    base = rng.normal(size=(n, K))
    acts = np.stack([base + 0.3 * rng.normal(size=(n, K)) for _ in range(S)])
    flipped = acts.copy()
    flipped[1] *= -1.0
    flipped[3, :, 2] *= -2.5  # sign and scale of one node in one seed
    s1, c1 = activation_stability(acts)
    s2, c2 = activation_stability(flipped)
    np.testing.assert_allclose(s1, s2, atol=1e-12)
    assert c1.sum() == c2.sum() == 0
    # Identical activations: S = 1.
    same, _ = activation_stability(np.stack([base] * 3))
    np.testing.assert_allclose(same, 1.0)

    node = np.repeat(np.arange(K), 5)
    w = rng.normal(size=(S, node.size))
    wf = w.copy()
    wf[0] *= -1.0
    wf[2, node == 4] *= -0.1
    k1, z1 = weight_stability(w, node, K)
    k2, _ = weight_stability(wf, node, K)
    np.testing.assert_allclose(k1, k2, atol=1e-12)
    assert z1.sum() == 0
    same_w, _ = weight_stability(np.stack([w[0]] * 3), node, K)
    np.testing.assert_allclose(same_w, 1.0)


def test_node_stability_by_hand_and_degenerate() -> None:
    a = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0], [4.0, 3.0, 2.0, 1.0]])
    acts = a[:, :, None]
    expected = np.mean(
        [abs(np.corrcoef(a[i], a[j])[0, 1]) for i in range(3) for j in range(i + 1, 3)]
    )
    s, _ = activation_stability(acts)
    assert s[0] == pytest.approx(expected)
    # A constant activation in one seed: its pairs count 0.
    const = acts.copy()
    const[2] = 5.0
    s_c, n_c = activation_stability(const)
    assert n_c[0] == 1
    assert s_c[0] == pytest.approx(abs(np.corrcoef(a[0], a[1])[0, 1]) / 3)
    # All-zero weights in one seed.
    w = np.array([[1.0, 2.0], [2.0, 4.0], [0.0, 0.0]])
    k, n_z = weight_stability(w, np.array([0, 0]), 1)
    assert n_z[0] == 1 and k[0] == pytest.approx(1 / 3)


# -----------------------------------------------------------------------------
# H4.
# -----------------------------------------------------------------------------


def _h4_frame(rng: np.random.Generator, R: int, shift: float) -> pd.DataFrame:
    sizes = rng.integers(5, 200, size=50)
    rows = []
    for m in range(R + 1):
        mask_id = "expert_tau1" if m == 0 else f"perm_s{m:04d}"
        h = rng.uniform(0.15, 0.35, size=sizes.size)
        S = 0.8 - 0.05 * np.log(sizes) + 0.5 * h + 0.01 * rng.normal(size=sizes.size)
        if m == 0:
            S = S + shift
        rows.append(
            pd.DataFrame(
                {
                    "mask_id": mask_id,
                    "kind": "expert" if m == 0 else "perm",
                    "S": S,
                    "log_size": np.log(sizes),
                    "h": h,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_h4_mask_level_p() -> None:
    rng = np.random.default_rng(2)
    R = 99
    up = h4_test(_h4_frame(rng, R, shift=0.05), "expert_tau1")
    assert up.n_permuted == R
    assert up.p == pytest.approx(1 / (R + 1))
    assert up.beta[1] < 0 and up.beta[2] > 0
    down = h4_test(_h4_frame(rng, R, shift=-0.05), "expert_tau1")
    assert down.p == pytest.approx(1.0)
    null = h4_test(_h4_frame(rng, R, shift=0.0), "expert_tau1")
    t = null.masks.set_index("mask_id")["T"]
    expected = (1 + int((t.drop("expert_tau1") >= t["expert_tau1"]).sum())) / (R + 1)
    assert null.p == pytest.approx(expected)
    # The leave-one-out fit equals an explicit refit without that mask.
    frame = _h4_frame(rng, 9, shift=0.0)
    res = h4_test(frame, "expert_tau1")
    keep = frame[(frame["kind"] == "perm") & (frame["mask_id"] != "perm_s0003")]
    X = np.column_stack([np.ones(len(keep)), keep["log_size"], keep["h"]])
    beta = np.linalg.lstsq(X, keep["S"].to_numpy(), rcond=None)[0]
    mine = frame[frame["mask_id"] == "perm_s0003"]
    Xm = np.column_stack([np.ones(len(mine)), mine["log_size"], mine["h"]])
    t3 = float(np.mean(mine["S"].to_numpy() - Xm @ beta))
    assert res.masks.set_index("mask_id").loc["perm_s0003", "T"] == pytest.approx(t3)


def test_mask_level_p_ties_and_errors() -> None:
    assert mask_level_p(0.1, [0.1, 0.0, 0.2]) == pytest.approx(3 / 4)
    with pytest.raises(ValueError):
        mask_level_p(np.nan, [0.1])
    with pytest.raises(ValueError):
        h4_test(_h4_frame(np.random.default_rng(3), 1, 0.0), "expert_tau1")


# -----------------------------------------------------------------------------
# One unit on synthetic data.
# -----------------------------------------------------------------------------


def _synthetic_unit_inputs():
    rng = np.random.default_rng(4)
    p, K, n_train, n_test = 40, 5, 80, 25
    mask = np.zeros((p, K), dtype=bool)
    for j in range(K):
        mask[6 * j : 6 * j + 6, j] = True
    mask[2, 1] = True  # one protein in two nodes
    unassigned = np.arange(30, p)
    factors = rng.normal(size=(n_train + n_test, K))
    X = rng.normal(scale=0.5, size=(n_train + n_test, p))
    for j in range(K):
        X[:, 6 * j : 6 * j + 6] += factors[:, [j]]
    X = (X - X[:n_train].mean(0)) / X[:n_train].std(0)
    cols = [f"x{i}" for i in range(p)]
    train = pd.DataFrame(X[:n_train].astype(np.float32), columns=cols)
    test = pd.DataFrame(X[n_train:].astype(np.float32), columns=cols)
    time = rng.uniform(100, 2000, size=n_train)
    event = rng.random(n_train) < 0.5
    return mask, unassigned, train, test, event, time


def test_fit_stability_unit_runs_and_is_deterministic() -> None:
    mask, unassigned, train, test, event, time = _synthetic_unit_inputs()

    def build(generator):
        return PathwayAutoencoder(
            mask, unassigned, d_u=2, l1_lambda=1e-4, l2_lambda=1e-5, generator=generator
        )

    settings = ConvergenceSettings(
        lr=1e-2, batch_size=32, tol=1e-4, window=5, max_epochs=40
    )
    kwargs = dict(alpha=1.0, seeds=(0, 1, 2), settings=settings)
    a = fit_stability_unit(build, train, test, event, time, **kwargs)
    b = fit_stability_unit(build, train, test, event, time, **kwargs)
    assert a.S.shape == a.kappa.shape == (5,)
    assert a.abs_beta.shape == (3, 5)
    assert np.all((a.S >= 0) & (a.S <= 1)) and np.all((a.kappa >= 0) & (a.kappa <= 1))
    assert all(f["max_abs_outside_mask"] == 0.0 for f in a.fits)
    assert all(f["head_warnings"] == 0 for f in a.fits)
    np.testing.assert_array_equal(a.S, b.S)
    np.testing.assert_array_equal(a.kappa, b.kappa)
    np.testing.assert_array_equal(a.abs_beta, b.abs_beta)
    assert [f["final_loss"] for f in a.fits] == [f["final_loss"] for f in b.fits]
    # The factor structure makes these nodes clearly identifiable.
    assert float(a.S.mean()) > 0.8


def test_unit_checkpoint_roundtrip(tmp_path: Path) -> None:
    mask, unassigned, train, test, event, time = _synthetic_unit_inputs()

    def build(generator):
        return PathwayAutoencoder(mask, unassigned, d_u=2, generator=generator)

    settings = ConvergenceSettings(
        lr=1e-2, batch_size=32, tol=1e-4, window=5, max_epochs=5
    )
    unit = fit_stability_unit(
        build, train, test, event, time, alpha=1.0, seeds=(0, 1), settings=settings
    )
    path = str(tmp_path / "rep1_outer0__expert_tau1.npz")
    save_unit(
        path,
        unit,
        coherence=np.full(5, 0.5),
        sizes=np.full(5, 6),
        key="abc",
        meta={"x": 1},
    )
    back = load_unit(path, "abc")
    assert back is not None
    np.testing.assert_array_equal(back["S"], unit.S)
    np.testing.assert_array_equal(back["abs_beta"], unit.abs_beta)
    assert back["fits"] == json.loads(json.dumps(unit.fits))
    assert back["meta"]["x"] == 1 and back["meta"]["n_latent"] == 7
    assert load_unit(path, "other") is None
    assert load_unit(str(tmp_path / "missing.npz")) is None


# -----------------------------------------------------------------------------
# Script helpers.
# -----------------------------------------------------------------------------


def test_chosen_params_per_family() -> None:
    script = _script()

    def params(lr: float, alpha: float) -> str:
        hp = {
            "lr": lr,
            "batch_size": 32,
            "d_u": 8,
            "l1_lambda": 1e-6,
            "l2_lambda": 1e-6,
        }
        return json.dumps({"hp": hp, "alpha": alpha, "alpha_index": 3})

    rows = []
    for outer in (0, 1):
        rows += [
            (1, outer, "expert_tau1", params(1e-3, 30.0)),
            (1, outer, "perm_s0001", params(2e-3, 100.0)),
            (1, outer, "perm_s0002", params(2e-3, 100.0)),
            (1, outer, "coexp_v01", params(3e-3, 300.0)),
            (2, outer, "expert_tau1", params(9e-3, 1.0)),
        ]
    table = pd.DataFrame(rows, columns=["rep", "outer_fold", "mask_id", "params"])
    chosen = script.chosen_params(table, 1, "expert_tau1", [0, 1])
    assert chosen[(0, "perm")]["hp"]["lr"] == 2e-3
    assert chosen[(1, "coexp")]["alpha"] == 300.0
    assert chosen[(0, "expert")]["hp"]["lr"] == 1e-3
    bad = table.copy()
    bad.loc[2, "params"] = params(5e-3, 100.0)
    with pytest.raises(ValueError, match="disagree"):
        script.chosen_params(bad, 1, "expert_tau1", [0, 1])
    with pytest.raises(ValueError, match="no coexp"):
        script.chosen_params(
            table[table["mask_id"] != "coexp_v01"], 1, "expert_tau1", [0]
        )
