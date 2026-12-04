"""Tests of the secondary contrasts (H2, H4, H5).

The new pure functions of :mod:`tfm.evaluation.contrasts` (reversal of a
contrast, H4 read from the stability table, Holm with each hypothesis's rule)
against hand cases and the inference toolkit, and
``scripts/08b_secondary_contrasts.py`` on synthetic stores (never real data):
it refuses to run with Gate G0 closed, keeps the primary contrasts' checks, averages
the co-expression versions on the right side, sets H5's p to 1, and writes
only aggregates.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from tests.test_contrasts import _fold_table, _labels, _write_base, _write_store
from tfm.evaluation.contrasts import (
    bootstrap_contrast,
    contrast_statistics,
    cw_all,
    fold_differences,
    h4_summary,
    holm_family,
    reverse_bootstrap,
    reverse_differences,
)
from tfm.evaluation.statistical import (
    corrected_resampled_t,
    holm,
    noninferiority,
    randomization_p,
)
from tfm.training.nested_cv import G0NotPassedError, make_cohort_data

ROOT = Path(__file__).resolve().parents[1]
FINGERPRINT = "a" * 64


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "secondary_contrasts", ROOT / "scripts" / "08b_secondary_contrasts.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------------------------
# Pure functions.
# -----------------------------------------------------------------------------


def test_h2_is_the_mean_over_versions_minus_the_expert() -> None:
    """Reversing expert − mean(versions) gives mean(versions) − expert exactly."""
    rng = np.random.default_rng(11)
    expert = 0.72 + rng.normal(scale=0.03, size=25)
    versions = {
        f"coexp_v{v:02d}": expert + 0.01 + rng.normal(scale=0.01, size=25)
        for v in range(1, 4)
    }
    table = _fold_table({"expert_tau1": list(expert), **versions}, reps=5)
    forward = fold_differences(table, "expert_tau1", table, list(versions))
    diffs = reverse_differences(forward)
    mean_versions = np.mean(np.vstack(list(versions.values())), axis=0)
    np.testing.assert_allclose(diffs["c_a"], mean_versions, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(diffs["c_b"], expert)
    np.testing.assert_array_equal(diffs["d"], -forward["d"].to_numpy())
    np.testing.assert_allclose(diffs["d"], mean_versions - expert, atol=1e-15)
    assert (diffs["n_masks_a"] == 3).all() and (diffs["n_masks_b"] == 1).all()
    assert (forward["n_masks_a"] == 1).all() and (forward["n_masks_b"] == 3).all()

    # The statistics of the reversed table are the exact mirror of the forward
    # ones, and the one-sided p is the toolkit's on d = versions − expert.
    back = contrast_statistics(diffs, "noninferiority", margins=(0.03, 0.02))
    fwd = contrast_statistics(forward, "noninferiority", margins=(0.03, 0.02))
    assert back["d_bar"] == -fwd["d_bar"] and back["se"] == fwd["se"]
    assert back["ci90_low"] == -fwd["ci90_high"]
    assert back["ci95_high"] == -fwd["ci95_low"]
    assert back["rho_folds"] == pytest.approx(fwd["rho_folds"], abs=1e-15)
    ct = corrected_resampled_t(mean_versions - expert, 80.0, 20.0)
    for m, suffix in ((0.03, "_m003"), (0.02, "_m002")):
        assert back[f"noninferiority_p{suffix}"] == pytest.approx(
            noninferiority(ct, m)[0], rel=1e-12
        )
    # The versions carry more signal here: d̄ > 0 and the p is small.
    assert back["d_bar"] > 0 and back["noninferiority_p_m003"] < 0.05
    with pytest.raises(ValueError, match="missing"):
        reverse_differences(forward.drop(columns=["n_masks_a"]))


def test_reverse_bootstrap_mirrors_the_forward_one(tmp_path: Path) -> None:
    labels = _labels()
    folds = {1: np.random.default_rng(101).permutation(np.arange(len(labels)) % 5)}
    _write_store(
        tmp_path,
        tmp_path,
        "arm",
        labels,
        folds,
        {"expert": 0.5, "v1": 1.0, "v2": 0.8},
    )
    pred = pd.read_parquet(tmp_path / "arm.parquet")
    table = pd.read_csv(tmp_path / "arm.csv")
    forward = bootstrap_contrast(
        pred, "expert", pred, ["v1", "v2"], labels, seed=3, n_boot=200
    )
    back = reverse_bootstrap(forward)
    assert back["boot_estimate"] == -forward["boot_estimate"]
    assert back["boot_cw_a"] == forward["boot_cw_b"]
    assert back["boot_ci95_low"] == -forward["boot_ci95_high"]
    assert back["boot_ci95_high"] == -forward["boot_ci95_low"]
    assert back["boot_rho"] == forward["boot_rho"]
    # The point estimate is mean C_w(versions) − C_w(expert).
    expected = np.mean([cw_all(table, "v1"), cw_all(table, "v2")]) - cw_all(
        table, "expert"
    )
    assert back["boot_estimate"] == pytest.approx(expected, abs=1e-12)
    assert back["boot_estimate"] > 0
    assert back["boot_ci95_low"] <= back["boot_estimate"] <= back["boot_ci95_high"]


def _stability_masks(
    t_perm: np.ndarray, t_expert: float, coexp_s: float
) -> pd.DataFrame:
    rows = [
        {
            "mask_id": "expert_tau1",
            "kind": "expert",
            "mean_S": 0.74,
            "mean_kappa": 0.65,
            "mean_h": 0.24,
            "T": t_expert,
            "p_h4": randomization_p(t_expert, t_perm),
        }
    ]
    for r, t in enumerate(t_perm, start=1):
        rows.append(
            {
                "mask_id": f"perm_s{r:04d}",
                "kind": "perm",
                "mean_S": 0.705 + 0.01 * r,
                "mean_kappa": 0.60 + 0.01 * r,
                "mean_h": 0.22,
                "T": float(t),
                "p_h4": np.nan,
            }
        )
    for v in (1, 2):
        rows.append(
            {
                "mask_id": f"coexp_v{v:02d}",
                "kind": "coexp",
                "mean_S": coexp_s + 0.001 * v,
                "mean_kappa": 0.9,
                "mean_h": 0.6,
                "T": np.nan,
                "p_h4": np.nan,
            }
        )
    return pd.DataFrame(rows)


def test_h4_is_read_and_checked_not_recomputed() -> None:
    t_perm = np.array([-0.01, 0.0, 0.002, 0.004, 0.01, -0.02, 0.003, 0.0, 0.006])
    table = _stability_masks(t_perm, 0.0025, coexp_s=0.95)
    out = h4_summary(table, n_permutations=9)
    # 4 permuted T at or above 0.0025 (0.003, 0.004, 0.006, 0.01): p = 5 / 10.
    assert out["n_at_or_above"] == 4 and out["p"] == pytest.approx(0.5)
    assert out["positive_control"] is True
    assert out["n_perm_s_at_or_above"] == 6  # 0.745 ... 0.795 >= 0.74
    assert out["mean_h_expert"] == pytest.approx(0.24)
    # A stored p that its own residuals do not imply is refused.
    bad = table.copy()
    bad.loc[bad["mask_id"] == "expert_tau1", "p_h4"] = 0.3
    with pytest.raises(ValueError, match="differs"):
        h4_summary(bad, n_permutations=9)
    with pytest.raises(ValueError, match="Expected 99"):
        h4_summary(table)
    # Co-expression not above every static mask: the control fails.
    weak = _stability_masks(t_perm, 0.0025, coexp_s=0.75)
    assert h4_summary(weak, n_permutations=9)["positive_control"] is False


def test_holm_with_h5_set_to_one_is_stricter() -> None:
    rules = {"H2": "lt", "H4": "le", "H5": "lt"}
    out = holm_family({"H2": 0.01, "H4": 0.02, "H5": 1.0}, rules)
    assert out["H2"]["p_holm"] == pytest.approx(0.03)
    assert out["H4"]["p_holm"] == pytest.approx(0.04)
    assert out["H5"]["p_holm"] == 1.0 and out["H5"]["concluded"] is False
    assert out["H2"]["concluded"] and out["H4"]["concluded"]
    # The rules differ only at the boundary: H4 concludes at p_adj = α.
    edge = holm_family({"H2": 0.001, "H4": 0.025, "H5": 1.0}, rules)
    assert edge["H4"]["p_holm"] == pytest.approx(0.05)
    assert edge["H4"]["concluded"] is True
    as_lt = holm_family(
        {"H2": 0.001, "H4": 0.025, "H5": 1.0}, {"H2": "lt", "H4": "lt", "H5": "lt"}
    )
    assert as_lt["H4"]["concluded"] is False
    # Holm is non-decreasing in each raw p: any real p of H5 would adjust H2
    # and H4 at most as much as p = 1 does.
    rng = np.random.default_rng(0)
    for _ in range(200):
        p2, p4, p5 = rng.random(3)
        strict = holm({"H2": p2, "H4": p4, "H5": 1.0})
        actual = holm({"H2": p2, "H4": p4, "H5": p5})
        assert strict["H2"] >= actual["H2"] - 1e-15
        assert strict["H4"] >= actual["H4"] - 1e-15
    with pytest.raises(ValueError, match="same hypotheses"):
        holm_family({"H2": 0.1}, {"H4": "lt"})
    with pytest.raises(ValueError, match="Unknown rule"):
        holm_family({"H2": 0.1}, {"H2": "gt"})


# -----------------------------------------------------------------------------
# The script on synthetic stores.
# -----------------------------------------------------------------------------


def _stability_log(fingerprint: str, p: float, control: bool) -> str:
    return (
        "Stability analysis\n"
        f"Data fingerprint : {fingerprint}\n"
        "    positive control (every co-expression version above every static mask "
        f"in mean S): {control}\n"
        "H4 (mask-level randomization test):\n"
        f"    p = (1 + #{{T_perm >= T_expert}}) / 10 = {p:.4f}\n"
    )


def _project(root: Path, gate_open: bool) -> tuple[object, Path, pd.DataFrame]:
    labels = _labels()
    rng = np.random.default_rng(7)
    folds = {rep: rng.permutation(np.arange(len(labels)) % 5) for rep in (1, 2)}
    pred_dir, table_dir = root / "predictions", root / "folds"
    # Co-expression versions carry more signal than the expert mask.
    masks = {"expert_tau1": 0.5, "coexp_v01": 1.2, "coexp_v02": 1.0, "coexp_v03": 1.1}
    _write_store(
        pred_dir, table_dir, "pae_cox", labels, folds, masks, fingerprint=FINGERPRINT
    )
    # Fit artifact: each co-expression fit received the proteins its mask covers.
    covered = {1: 4400, 2: 4500, 3: 4600}
    fit_rows, cov_rows = [], []
    for rep in (1, 2):
        for k in range(5):
            for seed in range(2):
                fit_rows.append((rep, k, "expert_tau1", seed, 5305))
            for v, n in covered.items():
                for seed in range(2):
                    fit_rows.append((rep, k, f"coexp_v{v:02d}", seed, n + k))
                cov_rows.append(
                    {
                        "rep": rep,
                        "outer_fold": k,
                        "inner_fold": np.nan,
                        "level": "outer",
                        "mask_id": f"coexp_v{v:02d}",
                        "variant": "primary",
                        "version": float(v),
                        "n_covered": n + k,
                        "coverage": (n + k) / 5305,
                    }
                )
                cov_rows.append(
                    {
                        "rep": rep,
                        "outer_fold": k,
                        "inner_fold": 0.0,
                        "level": "inner",
                        "mask_id": f"coexp_v{v:02d}",
                        "variant": "primary",
                        "version": float(v),
                        "n_covered": n + 300,
                        "coverage": (n + 300) / 5305,
                    }
                )
    fits = pd.DataFrame(
        fit_rows, columns=["rep", "outer_fold", "mask_id", "seed", "n_assigned"]
    )
    (pred_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    fits.to_parquet(pred_dir / "artifacts" / "pae_cox__fit.parquet")
    coverage_path = root / "coexpression_masks.csv"
    pd.DataFrame(cov_rows).to_csv(coverage_path, index=False)
    t_perm = np.array([-0.01, 0.0, 0.002, 0.004, 0.01, -0.02, 0.003, 0.0, 0.006])
    stab = _stability_masks(t_perm, -0.004, coexp_s=0.95)
    stab_path = root / "stability_masks.csv"
    stab.to_csv(stab_path, index=False)
    p_h4 = float(stab.loc[0, "p_h4"])
    log_path = root / "stability.txt"
    log_path.write_text(_stability_log(FINGERPRINT, p_h4, True), encoding="utf-8")

    real = OmegaConf.load(ROOT / "configs" / "experiment" / "secondary.yaml")
    block = OmegaConf.to_container(real["secondary"], resolve=False)
    assert isinstance(block, dict)
    block.update(
        {
            "reps": [1, 2],
            "n_boot": 100,
            "n_coexp_versions": 3,
            "coverage": {"table": str(coverage_path), "n_assigned_expert": 5305},
            "stability": {
                "masks_table": str(stab_path),
                "log": str(log_path),
                "n_permutations": 9,
            },
            "primary_table": str(root / "absent.csv"),
            "outputs": {
                key: str(root / "out" / Path(str(value)).name)
                for key, value in block["outputs"].items()
            },
        }
    )
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "preregistration": {"g0_passed": gate_open},
            "data": {
                "outputs": {
                    "predictions_dir": str(pred_dir),
                    "fold_tables_dir": str(table_dir),
                    "nested_cv_checkpoint_dir": str(root / "ckpt"),
                }
            },
            "secondary": block,
        }
    )
    base = _write_base(root / f"base_{gate_open}.yaml", gate_open)
    return cfg, base, labels


def test_script_on_synthetic_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    calls: list[bool] = []
    labels = _labels()

    def fake_load(cfg: object, *, with_proteomics: bool, base_yaml: Path | None = None):
        calls.append(with_proteomics)
        return make_cohort_data(
            labels.index.to_numpy(),
            labels["time"].to_numpy(),
            labels["event"].to_numpy(),
            pd.DataFrame(index=labels.index),
        )

    monkeypatch.setattr(script, "load_cohort_data", fake_load)

    # Gate closed: nothing is read or written.
    cfg, base, _ = _project(tmp_path / "closed", gate_open=False)
    with pytest.raises(G0NotPassedError):
        script.run_secondary(cfg, base_yaml=base)
    assert not calls and not (tmp_path / "closed" / "out").exists()

    root = tmp_path / "open"
    cfg, base, _ = _project(root, gate_open=True)
    result = script.run_secondary(cfg, base_yaml=base)
    assert calls == [False]  # labels only, never the proteome
    table = result["table"].set_index("hypothesis")
    assert list(table.index) == ["H2", "H4", "H5"]
    h2, h4, h5 = table.loc["H2"], table.loc["H4"], table.loc["H5"]
    # H2 = mean over the versions − expert: positive here, on 10 folds.
    assert h2["n_folds"] == 10 and h2["n_masks_a"] == 3
    assert h2["estimate"] > 0 and h2["d_bar"] == h2["estimate"]
    fold_table = pd.read_csv(root / "folds" / "pae_cox.csv")
    expected_cw = np.mean([cw_all(fold_table, f"coexp_v{v:02d}") for v in (1, 2, 3)])
    assert h2["c_w_a"] == pytest.approx(expected_cw)
    assert h2["boot_cw_a"] == pytest.approx(expected_cw)
    assert h2["c_w_b"] == pytest.approx(cw_all(fold_table, "expert_tau1"))
    # Coverage of the outer masks: (4400..4604) / 5305; fits checked.
    assert h2["coverage_outer_min"] == pytest.approx(4400 / 5305)
    assert h2["coverage_outer_max"] == pytest.approx(4604 / 5305)
    assert h2["n_coexp_masks_outer"] == 30 and h2["n_fits_checked"] == 60
    # H4 read from the table; H5 not run with p = 1.
    assert h4["p_raw"] == pytest.approx(
        randomization_p(
            -0.004,
            [
                -0.01,
                0.0,
                0.002,
                0.004,
                0.01,
                -0.02,
                0.003,
                0.0,
                0.006,
            ],
        )
    )
    assert h5["status"] == "not_run" and h5["p_raw"] == 1.0 and h5["p_holm"] == 1.0
    adjusted = holm({"H2": h2["p_raw"], "H4": h4["p_raw"], "H5": 1.0})
    for name in ("H2", "H4", "H5"):
        assert table.loc[name, "p_holm"] == pytest.approx(adjusted[name])
        assert table.loc[name, "p_holm"] >= table.loc[name, "p_raw"]
    assert h2["p_raw_m002"] >= h2["p_raw"]
    out = root / "out"
    names = {p.name for p in out.iterdir()}
    assert names == {
        "secondary_contrasts.csv",
        "secondary_contrasts.md",
        "secondary_contrasts_folds.csv",
        "secondary_contrasts.tex",
        "secondary_contrasts.txt",
    }
    folds = pd.read_csv(out / "secondary_contrasts_folds.csv")
    np.testing.assert_allclose(folds["d"], folds["c_coexp_mean"] - folds["c_expert"])
    # Aggregates only: no patient identifier in any output.
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8")
        found = [r for r in labels.index if re.search(rf"(?<![\d.]){r}(?![\d.])", text)]
        assert not found, path.name


def test_script_refuses_inconsistent_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    labels = _labels()

    def fake_load(cfg: object, *, with_proteomics: bool, base_yaml: Path | None = None):
        return make_cohort_data(
            labels.index.to_numpy(),
            labels["time"].to_numpy(),
            labels["event"].to_numpy(),
            pd.DataFrame(index=labels.index),
        )

    monkeypatch.setattr(script, "load_cohort_data", fake_load)
    root = tmp_path / "p"
    cfg, base, _ = _project(root, gate_open=True)
    # H5 cannot be declared run until the decline analysis defines its store.
    cfg.secondary.h5.status = "run"
    with pytest.raises(ValueError, match="decline analysis"):
        script.run_secondary(cfg, base_yaml=base)
    cfg.secondary.h5.status = "not_run"
    # The stability run was made on other data.
    log = root / "stability.txt"
    original = log.read_text(encoding="utf-8")
    log.write_text(original.replace("a" * 64, "b" * 64), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different data"):
        script.run_secondary(cfg, base_yaml=base)
    log.write_text(original.replace("= 0.", "= 0.1"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from the table"):
        script.run_secondary(cfg, base_yaml=base)
    log.write_text(original, encoding="utf-8")
    # A co-expression fit that received other proteins than its mask covers.
    fit_path = root / "predictions" / "artifacts" / "pae_cox__fit.parquet"
    fits = pd.read_parquet(fit_path)
    fits.loc[fits["mask_id"] == "coexp_v02", "n_assigned"] += 1
    fits.to_parquet(fit_path)
    with pytest.raises(ValueError, match="other than its mask covers"):
        script.run_secondary(cfg, base_yaml=base)
    fits.loc[fits["mask_id"] == "coexp_v02", "n_assigned"] -= 1
    fits.to_parquet(fit_path)
    # A fold table that disagrees with its predictions (as in the primary contrasts).
    table_path = root / "folds" / "pae_cox.csv"
    table = pd.read_csv(table_path)
    table.loc[0, "n_concordant"] += 1.0
    table.to_csv(table_path, index=False, lineterminator="\n")
    with pytest.raises(RuntimeError, match="pair counts"):
        script.run_secondary(cfg, base_yaml=base)


def test_stability_log_parser() -> None:
    script = _script()
    parsed = script.parse_stability_log(_stability_log("c" * 64, 0.79, True))
    assert parsed == {
        "p": 0.79,
        "denominator": 10,
        "positive_control": True,
        "data_fingerprint": "c" * 64,
    }
    with pytest.raises(ValueError, match="lacks"):
        script.parse_stability_log("nothing here")


def test_real_secondary_contrasts_table() -> None:
    """The written table of the real run (skips without it; aggregates only)."""
    path = ROOT / "reports" / "tables" / "secondary_contrasts.csv"
    if not path.exists():
        pytest.skip("secondary_contrasts.csv not written yet.")
    table = pd.read_csv(path).set_index("hypothesis")
    assert list(table.index) == ["H2", "H4", "H5"]
    h2, h4, h5 = table.loc["H2"], table.loc["H4"], table.loc["H5"]
    assert h2["n_folds"] == 25 and h2["df"] == 24 and h2["n_masks_a"] == 10
    assert h2["ci95_low"] <= h2["ci90_low"] <= h2["d_bar"] <= h2["ci90_high"]
    assert h2["ci90_high"] <= h2["ci95_high"]
    assert h2["boot_n"] == 2000
    assert h2["n_coexp_masks_outer"] == 250 and h2["n_coexp_masks_all"] == 1000
    assert 0.80 < h2["coverage_outer_min"] <= h2["coverage_outer_max"] < 0.91
    assert h2["coverage_all_min"] == pytest.approx(0.807, abs=5e-4)
    assert h2["coverage_all_max"] == pytest.approx(0.905, abs=5e-4)
    assert h4["h4_n_permutations"] == 99 and h4["p_raw"] == pytest.approx(0.79)
    assert bool(h4["h4_positive_control"])
    assert h5["status"] == "not_run" and h5["p_raw"] == 1.0 and h5["p_holm"] == 1.0
    adjusted = holm({"H2": h2["p_raw"], "H4": h4["p_raw"], "H5": 1.0})
    for name in ("H2", "H4", "H5"):
        assert table.loc[name, "p_holm"] == pytest.approx(adjusted[name])
