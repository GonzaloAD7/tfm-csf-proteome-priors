"""Tests of the primary contrasts (H1, H3).

The pure functions of :mod:`tfm.evaluation.contrasts` against hand cases and
the inference toolkit, and ``scripts/08_run_ablation.py`` on synthetic
stores (never real data): it refuses to run with Gate G0 closed, checks the
stores before computing, and writes only aggregates.
"""

from __future__ import annotations

import importlib.util
import json
import re
import zlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from tfm.evaluation.contrasts import (
    ContrastSpec,
    arm_summary,
    bootstrap_contrast,
    contrast_statistics,
    cw_all,
    cw_by_rep,
    fold_differences,
    margin_suffix,
    randomization_test,
)
from tfm.evaluation.metrics import concordance_by_fold
from tfm.evaluation.statistical import (
    classify_h1,
    corrected_resampled_t,
    noninferiority,
    paired_bootstrap_cw,
    superiority,
    tost,
    upper_bound,
)
from tfm.training.nested_cv import (
    FOLD_TABLE_COLUMNS,
    G0NotPassedError,
    make_cohort_data,
)

ROOT = Path(__file__).resolve().parents[1]


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_ablation", ROOT / "scripts" / "08_run_ablation.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------------------------
# Synthetic stores.
# -----------------------------------------------------------------------------

N_PATIENTS = 120


def _labels(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rids = np.arange(900001, 900001 + N_PATIENTS)
    signal = rng.normal(size=N_PATIENTS)
    time = rng.exponential(1000.0 * np.exp(-0.7 * signal)) + 30.0
    event = rng.random(N_PATIENTS) < 0.6
    return pd.DataFrame(
        {"time": np.round(time), "event": event, "signal": signal}, index=rids
    ).rename_axis("RID")


def _folds(reps: list[int]) -> dict[int, np.ndarray]:
    """Fold label (0-4) of every patient in each repetition."""
    out = {}
    for rep in reps:
        rng = np.random.default_rng(100 + rep)
        out[rep] = rng.permutation(np.arange(N_PATIENTS) % 5)
    return out


def _write_store(
    pred_dir: Path,
    table_dir: Path,
    arm: str,
    labels: pd.DataFrame,
    folds: dict[int, np.ndarray],
    masks: dict[str, float],
    *,
    fingerprint: str = "f" * 64,
) -> None:
    """Predictions, a consistent fold table and the metadata of one arm.

    ``masks`` maps each mask to the weight of the true signal in its risk.
    """
    rows = []
    for mask, weight in masks.items():
        rng = np.random.default_rng(zlib.crc32(f"{arm}/{mask}".encode()))
        noise = rng.normal(size=N_PATIENTS)
        for rep, fold in folds.items():
            risk = weight * labels["signal"].to_numpy() + noise + 0.01 * rep
            for k in range(5):
                idx = np.flatnonzero(fold == k)
                for i in idx:
                    rows.append(
                        (rep, k, int(labels.index[i]), mask, -1, float(risk[i]))
                    )
    pred = pd.DataFrame(
        rows, columns=["rep", "outer_fold", "RID", "mask_id", "seed", "risk"]
    )
    pred_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(pred_dir / f"{arm}.parquet")
    table_rows = []
    for mask, by_mask in pred.groupby("mask_id"):
        lab = labels.loc[by_mask["RID"].to_numpy()]
        codes = by_mask["rep"].to_numpy() * 1000 + by_mask["outer_fold"].to_numpy()
        counts = concordance_by_fold(
            lab["time"].to_numpy(float),
            lab["event"].to_numpy(bool),
            by_mask["risk"].to_numpy(float),
            codes,
        )
        for _, c in counts.iterrows():
            n_test = int((codes == c["fold"]).sum())
            table_rows.append(
                {
                    "rep": int(c["fold"]) // 1000,
                    "outer_fold": int(c["fold"]) % 1000,
                    "mask_id": mask,
                    "n_train": N_PATIENTS - n_test,
                    "n_test": n_test,
                    "n_events": int(lab["event"].to_numpy()[codes == c["fold"]].sum()),
                    "c_harrell": float(c["c_harrell"]),
                    "n_concordant": float(c["n_concordant"]),
                    "n_comparable": int(c["n_comparable"]),
                    "uno_c": float(c["c_harrell"]),
                    "auc_24": 0.7,
                    "auc_36": 0.75,
                    "params": "{}",
                }
            )
    table = pd.DataFrame(table_rows)[list(FOLD_TABLE_COLUMNS)]
    table.to_csv(table_dir / f"{arm}.csv", index=False, lineterminator="\n")
    identity = {
        "arm": arm,
        "data_fingerprint": fingerprint,
        "uno_tau_days": 1461.0,
        "auc_days": {"auc_24": 730.0, "auc_36": 1095.0},
        "base_seed": 42,
        "remove_pc1": False,
        "runner_version": 1,
    }
    meta = {"identity": identity, "arm_config": {}, "files": {}, "store_name": arm}
    (pred_dir / f"{arm}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _fold_table(c: dict[str, list[float]], reps: int = 1) -> pd.DataFrame:
    """A fold table with given per-fold C for each mask (equal fold sizes)."""
    rows = []
    for mask, values in c.items():
        for j, value in enumerate(values):
            rows.append(
                {
                    "rep": 1 + j // 5 if reps > 1 else 1,
                    "outer_fold": j % 5 if reps > 1 else j,
                    "mask_id": mask,
                    "n_train": 80,
                    "n_test": 20,
                    "c_harrell": value,
                    "n_concordant": value * 100.0,
                    "n_comparable": 100,
                    "uno_c": value,
                    "auc_24": 0.7,
                    "auc_36": np.nan,
                }
            )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Pure functions.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("shift", [-0.02, 0.0, 0.004, 0.02, 0.05])
def test_superiority_is_the_95_interval_above_zero(shift: float) -> None:
    rng = np.random.default_rng(3)
    d = shift + rng.normal(scale=0.02, size=25)
    ct = corrected_resampled_t(d, 271.2, 67.8)
    p, superior = superiority(ct)
    assert superior == (ct.ci95[0] > 0)
    assert p == (ct.p_two_sided if ct.estimate > 0 else 1.0)
    with pytest.raises(ValueError):
        superiority(ct, alpha=1.5)


def test_fold_differences_average_cindices_not_predictions() -> None:
    a = _fold_table({"expert": [0.70, 0.72, 0.71, 0.69, 0.73]})
    b = _fold_table(
        {"p1": [0.68, 0.70, 0.70, 0.70, 0.71], "p2": [0.70, 0.72, 0.68, 0.66, 0.73]}
    )
    diffs = fold_differences(a, "expert", b, ["p1", "p2"])
    np.testing.assert_allclose(diffs["c_b"], [0.69, 0.71, 0.69, 0.68, 0.72])
    np.testing.assert_allclose(diffs["d"], [0.01, 0.01, 0.02, 0.01, 0.01])
    assert (diffs["n_masks_b"] == 2).all()
    # A fold missing for one comparator mask, or other fold sizes, refuses.
    with pytest.raises(ValueError, match="folds"):
        fold_differences(a, "expert", b[b.index != 3], ["p1", "p2"])
    other = b.copy()
    other.loc[other["mask_id"] == "p2", "n_train"] = 81
    with pytest.raises(ValueError, match="sizes"):
        fold_differences(a, "expert", other, ["p1", "p2"])
    with pytest.raises(ValueError, match="no row"):
        fold_differences(a, "expert", b, ["p3"])


def test_contrast_statistics_match_the_toolkit() -> None:
    rng = np.random.default_rng(5)
    c_b = 0.72 + rng.normal(scale=0.03, size=25)
    c_a = c_b + 0.004 + rng.normal(scale=0.01, size=25)
    diffs = pd.DataFrame(
        {"c_a": c_a, "c_b": c_b, "d": c_a - c_b, "n_train": 271, "n_test": 68}
    )
    ct = corrected_resampled_t(c_a - c_b, 271.0, 68.0)
    h1 = contrast_statistics(diffs, "h1", margins=(0.03, 0.02))
    assert h1["d_bar"] == pytest.approx(ct.estimate)
    assert h1["ci90_low"] == ct.ci90[0] and h1["ci95_high"] == ct.ci95[1]
    assert h1["upper_bound_95"] == pytest.approx(upper_bound(ct))
    assert h1["superiority_p"] == superiority(ct)[0]
    for m in (0.03, 0.02):
        s = margin_suffix(m)
        assert h1[f"tost_p{s}"] == tost(ct, m)[0]
        assert h1[f"h1_reading{s}"] == classify_h1(ct.ci90, ct.ci95, m)
    assert h1["rho_folds"] == pytest.approx(np.corrcoef(c_a, c_b)[0, 1])
    ni = contrast_statistics(diffs, "noninferiority", margins=(0.03,))
    assert ni["noninferiority_p_m003"] == noninferiority(ct, 0.03)[0]
    assert "tost_p_m003" not in ni
    desc = contrast_statistics(diffs, "descriptive")
    assert "superiority_p" not in desc and "noninferior_m003" not in desc
    assert margin_suffix(0.03) == "_m003" and margin_suffix(0.1) == "_m010"
    with pytest.raises(ValueError):
        margin_suffix(0.025)
    with pytest.raises(ValueError):
        contrast_statistics(diffs, "other")
    with pytest.raises(ValueError):
        ContrastSpec("x", "H1", "decides", "h1", "a", "m", "b", ("p", "p"))


def test_randomization_averages_cw_over_repetitions() -> None:
    # Two repetitions of five folds; C_w per repetition = mean of equal folds.
    table = _fold_table(
        {
            "expert": [0.70] * 5 + [0.74] * 5,  # mean over reps 0.72
            "p1": [0.73] * 5 + [0.73] * 5,  # 0.73 >= expert
            "p2": [0.71] * 5 + [0.71] * 5,  # 0.71
            "p3": [0.72] * 5 + [0.72] * 5,  # 0.72 = expert (tie counts against)
        },
        reps=2,
    )
    np.testing.assert_allclose(cw_by_rep(table, "expert"), [0.70, 0.74])
    assert cw_all(table, "expert") == pytest.approx(0.72)
    both = randomization_test(table, "expert", ["p1", "p2", "p3"], [1, 2])
    assert both.stat_expert == pytest.approx(0.72)
    assert both.n_at_or_above == 2 and both.p == pytest.approx(3 / 4)
    only1 = randomization_test(table, "expert", ["p1", "p2", "p3"], [1])
    assert only1.stat_expert == pytest.approx(0.70) and only1.p == pytest.approx(1.0)
    with pytest.raises(ValueError, match="lacks"):
        randomization_test(table[table["rep"] == 1], "expert", ["p1"], [1, 2])


def test_bootstrap_contrast_equals_the_toolkit_and_needs_aligned_rows(
    tmp_path: Path,
) -> None:
    labels = _labels()
    folds = _folds([1, 2])
    _write_store(
        tmp_path, tmp_path, "arm", labels, folds, {"e": 1.0, "p1": 0.5, "p2": 0.2}
    )
    pred = pd.read_parquet(tmp_path / "arm.parquet")
    out = bootstrap_contrast(pred, "e", pred, ["p1", "p2"], labels, seed=7, n_boot=200)
    rows = pred[pred["mask_id"] == "e"].sort_values(["rep", "outer_fold", "RID"])
    risks_b = [
        pred[pred["mask_id"] == m].sort_values(["rep", "outer_fold", "RID"])["risk"]
        for m in ("p1", "p2")
    ]
    lab = labels.loc[rows["RID"]]
    direct = paired_bootstrap_cw(
        lab["time"].to_numpy(),
        lab["event"].to_numpy(),
        rows["risk"].to_numpy(),
        np.vstack(risks_b),
        rows["rep"].to_numpy() * 1000 + rows["outer_fold"].to_numpy(),
        seed=7,
        n_boot=200,
    )
    assert out["boot_estimate"] == pytest.approx(direct.estimate)
    assert out["boot_ci95_low"] == pytest.approx(direct.ci[0])
    assert out["boot_rho"] == pytest.approx(direct.rho)
    shifted = pred.copy()
    shifted.loc[
        (shifted["mask_id"] == "p1") & (shifted["RID"] == 900001), "outer_fold"
    ] = 9
    with pytest.raises(ValueError, match="exactly the rows"):
        bootstrap_contrast(pred, "e", shifted, ["p1"], labels, seed=7, n_boot=10)


def test_arm_summary_of_one_mask_and_of_a_mean() -> None:
    table = _fold_table(
        {"e": [0.70, 0.72, 0.74, 0.76, 0.78], "p1": [0.6] * 5, "p2": [0.8] * 5}
    )
    one = arm_summary(table, ["e"])
    assert one["c_w"] == pytest.approx(0.74)
    assert one["c_fold_min"] == pytest.approx(0.70) and one["auc_36"] != one["auc_36"]
    mean = arm_summary(table, ["p1", "p2"])
    assert mean["n_masks"] == 2 and mean["c_w"] == pytest.approx(0.70)
    assert mean["c_fold_max"] == pytest.approx(0.70)


# -----------------------------------------------------------------------------
# The script on synthetic stores.
# -----------------------------------------------------------------------------


def _write_base(path: Path, passed: bool) -> Path:
    text = f"preregistration:\n  g0_passed: {str(passed).lower()}\n"
    path.write_text(text, encoding="utf-8")
    return path


def _project(root: Path, gate_open: bool) -> tuple[object, Path, pd.DataFrame]:
    labels = _labels()
    folds = _folds([1, 2])
    pred_dir, table_dir = root / "predictions", root / "folds"
    perms = {f"perm_s{r:04d}": 0.3 for r in range(1, 6)}
    _write_store(
        pred_dir, table_dir, "pae_cox", labels, folds, {"expert_tau1": 1.5, **perms}
    )
    _write_store(
        pred_dir, table_dir, "pc1_cox", labels, folds, {"expert_tau1": 0.5, **perms}
    )
    for arm, weight in (
        ("tabpfn_interval", 0.9),
        ("logit_interval", 0.8),
        ("coxnet", 0.85),
    ):
        _write_store(pred_dir, table_dir, arm, labels, folds, {"none": weight})
    real = OmegaConf.load(ROOT / "configs" / "experiment" / "ablation.yaml")
    block = OmegaConf.to_container(real["ablation"], resolve=False)
    assert isinstance(block, dict)
    block.update(
        {
            "reps": [1, 2],
            "n_boot": 100,
            "n_permutations": 3,
            "randomization": [
                {"contrast": "h1_pae_cox", "reps": [1, 2], "n_permutations": 3},
                {"contrast": "h1_pc1_cox", "reps": [1], "n_permutations": 5},
            ],
            "contrasts": [
                c
                for c in block["contrasts"]
                if c["name"] in ("h1_pae_cox", "h1_pc1_cox", "h3", "practical")
            ],
            "arms": [
                {"arm": "coxnet", "masks": ["none"]},
                {"arm": "pae_cox", "masks": ["expert_tau1"]},
                {"arm": "pae_cox", "masks": "permuted"},
                {"arm": "tabpfn_interval", "masks": ["none"]},
            ],
            "pc1_cox_h1_table": str(root / "absent.csv"),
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
            "ablation": block,
        }
    )
    base = _write_base(root / f"base_{gate_open}.yaml", gate_open)
    return cfg, base, labels


def test_script_on_synthetic_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    calls: list[bool] = []

    def fake_load(cfg: object, *, with_proteomics: bool, base_yaml: Path | None = None):
        calls.append(with_proteomics)
        lab = labels
        return make_cohort_data(
            lab.index.to_numpy(),
            lab["time"].to_numpy(),
            lab["event"].to_numpy(),
            pd.DataFrame(index=lab.index),
        )

    monkeypatch.setattr(script, "load_cohort_data", fake_load)

    # Gate closed: nothing is read or written.
    cfg, base, labels = _project(tmp_path / "closed", gate_open=False)
    with pytest.raises(G0NotPassedError):
        script.run_ablation(cfg, base_yaml=base)
    assert not calls and not (tmp_path / "closed" / "out").exists()

    cfg, base, labels = _project(tmp_path / "open", gate_open=True)
    result = script.run_ablation(cfg, base_yaml=base)
    assert calls == [False]  # labels only, never the proteome
    contrasts = result["contrasts"].set_index("contrast")
    assert list(contrasts.index) == ["h1_pae_cox", "h1_pc1_cox", "h3", "practical"]
    # The expert mask carries more signal than the permuted ones here.
    assert contrasts.loc["h1_pae_cox", "d_bar"] > 0
    assert contrasts.loc["h1_pae_cox", "n_folds"] == 10
    assert contrasts.loc["h1_pae_cox", "rand_n_controls"] == 3
    assert contrasts.loc["h1_pc1_cox", "rand_n_controls"] == 5
    assert contrasts.loc["h1_pc1_cox", "rand_reps"] == "1"
    for name in ("h1_pae_cox", "h3"):
        assert 0 <= contrasts.loc[name, "holm_with_equivalence_p"] <= 1
    out = tmp_path / "open" / "out"
    names = {p.name for p in out.iterdir()}
    assert names == {
        "primary_contrasts.csv",
        "primary_contrasts.md",
        "primary_contrasts_folds.csv",
        "primary_contrasts_arms.csv",
        "primary_contrasts.tex",
        "primary_contrasts_arms.tex",
        "primary_contrasts.txt",
    }
    # Aggregates only: no patient identifier in any output.
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8")
        found = [r for r in labels.index if re.search(rf"(?<![\d.]){r}(?![\d.])", text)]
        assert not found, path.name
    folds = pd.read_csv(out / "primary_contrasts_folds.csv")
    assert len(folds) == 4 * 10
    # A store that disagrees with its predictions stops the run.
    table_path = tmp_path / "open" / "folds" / "coxnet.csv"
    table = pd.read_csv(table_path)
    table.loc[0, "n_concordant"] += 1.0
    table.to_csv(table_path, index=False, lineterminator="\n")
    with pytest.raises(RuntimeError, match="pair counts"):
        script.run_ablation(cfg, base_yaml=base)


def test_stores_must_share_data_and_settings(tmp_path: Path) -> None:
    script = _script()
    same = {
        "data_fingerprint": "a",
        "uno_tau_days": 1461.0,
        "auc_days": {},
        "base_seed": 42,
        "remove_pc1": False,
        "runner_version": 1,
    }
    script.check_shared_identity({"x": same, "y": dict(same)})
    with pytest.raises(RuntimeError, match="data_fingerprint"):
        script.check_shared_identity({"x": same, "y": same | {"data_fingerprint": "b"}})
    with pytest.raises(RuntimeError, match="remove_pc1"):
        script.check_shared_identity({"x": same, "y": same | {"remove_pc1": True}})


def test_stored_pc1_quantities_are_checked() -> None:
    script = _script()
    row = {
        "d_bar": -0.004,
        "se": 0.015,
        "ci90_low": -0.03,
        "ci90_high": 0.022,
        "ci95_low": -0.035,
        "ci95_high": 0.027,
        "p_two_sided": 0.81,
        "rand_stat_expert": 0.729,
        "rand_p": 0.16,
    }
    stored = pd.DataFrame(
        [
            {
                "d_bar": -0.004,
                "se": 0.015,
                "ci90_low": -0.03,
                "ci90_high": 0.022,
                "ci95_low": -0.035,
                "ci95_high": 0.027,
                "p_two_sided": 0.81,
                "cw_expert": 0.729,
                "p_randomization": 0.16,
            }
        ]
    )
    lines = script.compare_stored_pc1(stored, row)
    assert all(line.endswith("MATCH") for line in lines)
    with pytest.raises(RuntimeError, match="p_randomization"):
        script.compare_stored_pc1(stored, row | {"rand_p": 0.2})


def test_real_primary_contrasts_table() -> None:
    """The written table of the real run (skips without it; aggregates only)."""
    path = ROOT / "reports" / "tables" / "primary_contrasts.csv"
    if not path.exists():
        pytest.skip("primary_contrasts.csv not written yet.")
    table = pd.read_csv(path).set_index("contrast")
    assert list(table.index) == [
        "h1_pae_cox",
        "h1_pc1_cox",
        "h3",
        "practical",
        "tabpfn_vs_hgb",
        "hgb_vs_logit",
    ]
    assert (table["n_folds"] == 25).all() and (table["df"] == 24).all()
    assert table.loc["h1_pae_cox", "n_masks_b"] == 30
    assert table.loc["h1_pc1_cox", "n_masks_b"] == 30
    assert table.loc["h1_pae_cox", "rand_n_controls"] == 30
    assert table.loc["h1_pc1_cox", "rand_n_controls"] == 999
    assert (table["ci95_low"] <= table["ci90_low"]).all()
    assert (table["ci90_high"] <= table["ci95_high"]).all()
    assert table["rho_folds"].between(-1, 1).all()
    assert (table["boot_n"] == 2000).all()
