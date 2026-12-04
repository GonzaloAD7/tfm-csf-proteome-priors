"""Tests of the result figures, the cohort figures and the final tables.

The pure functions of :mod:`tfm.evaluation.report_figures` and
:mod:`tfm.data.cohort_report` against the toolkit, scikit-survival and SciPy
on synthetic data; ``scripts/10_results_figures.py`` on synthetic fold tables
(Gate G0 closed reads and writes nothing; the randomization test must equal
the stored one; no patient identifier in any output). The last two tests read
the outputs of the real runs and skip without them.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy import stats
from sksurv.compare import compare_survival
from sksurv.nonparametric import kaplan_meier_estimator

from tfm.data.cohort_report import (
    cohort_flow_counts,
    km_curve,
    logrank,
    number_at_risk,
    survival_at,
    table1,
)
from tfm.evaluation.contrasts import cw_all, randomization_test
from tfm.evaluation.metrics import make_structured_target
from tfm.evaluation.report_figures import (
    arm_interval,
    calibration_by_bin,
    forest_rows,
    randomization_values,
)
from tfm.evaluation.statistical import corrected_resampled_t
from tfm.training.nested_cv import G0NotPassedError, make_cohort_data

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str, file: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fold_table(masks: dict[str, float], reps: int = 2, seed: int = 0) -> pd.DataFrame:
    """A fold table: per-fold C around each mask's level, 5 folds per rep."""
    rng = np.random.default_rng(seed)
    rows = []
    for mask, level in masks.items():
        for rep in range(1, reps + 1):
            for k in range(5):
                c = float(np.clip(level + rng.normal(scale=0.03), 0.05, 0.95))
                comparable = int(rng.integers(900, 1100))
                rows.append(
                    {
                        "rep": rep,
                        "outer_fold": k,
                        "mask_id": mask,
                        "n_train": 120,
                        "n_test": 30,
                        "n_events": 15,
                        "c_harrell": c,
                        "n_concordant": c * comparable,
                        "n_comparable": comparable,
                        "uno_c": c,
                        "auc_24": c,
                        "auc_36": c,
                        "params": "{}",
                    }
                )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Result figures: pure functions.
# -----------------------------------------------------------------------------


def _contrast_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = pd.DataFrame(
        {
            "contrast": ["h1", "h3"],
            "d_bar": [0.01, -0.02],
            "ci90_low": [-0.01, -0.04],
            "ci90_high": [0.03, 0.0],
            "ci95_low": [-0.02, -0.05],
            "ci95_high": [0.04, 0.01],
        }
    )
    secondary = pd.DataFrame(
        {
            "hypothesis": ["H2", "H4"],
            "d_bar": [0.005, np.nan],
            "ci90_low": [-0.01, np.nan],
            "ci90_high": [0.02, np.nan],
            "ci95_low": [-0.015, np.nan],
            "ci95_high": [0.025, np.nan],
        }
    )
    return primary, secondary


def test_forest_rows_follow_the_spec() -> None:
    primary, secondary = _contrast_tables()
    spec = [
        {"source": "secondary", "key": "H2", "label": "b", "role": "secondary"},
        {"source": "primary", "key": "h1", "label": "a", "role": "decides"},
    ]
    rows = forest_rows(primary, secondary, spec)
    assert list(rows["label"]) == ["b", "a"]
    assert rows.loc[1, "ci95_high"] == 0.04 and rows.loc[0, "d_bar"] == 0.005
    with pytest.raises(ValueError, match="not in"):
        forest_rows(
            primary, secondary, [{"source": "primary", "key": "x", "label": ""}]
        )
    with pytest.raises(ValueError, match="no interval"):
        forest_rows(
            primary, secondary, [{"source": "secondary", "key": "H4", "label": ""}]
        )


def test_randomization_values_equal_task_71_and_are_checked() -> None:
    masks = {"expert": 0.72, **{f"perm_s{r:04d}": 0.70 for r in range(1, 6)}}
    table = _fold_table(masks)
    controls = [f"perm_s{r:04d}" for r in range(1, 6)]
    direct = randomization_test(table, "expert", controls, [1, 2])
    stored = direct.summary()
    got = randomization_values(table, "expert", controls, [1, 2], stored=stored)
    assert got.stat_expert == direct.stat_expert and got.p == direct.p
    np.testing.assert_array_equal(got.stats_control, direct.stats_control)
    with pytest.raises(RuntimeError, match="rand_p"):
        randomization_values(
            table, "expert", controls, [1, 2], stored=stored | {"rand_p": 0.123}
        )


def test_arm_interval_is_the_corrected_t_of_the_per_fold_c() -> None:
    table = _fold_table({"a": 0.7, "b": 0.74, "c": 0.66}, seed=3)
    one = arm_interval(table, ["a"])
    rows = table[table["mask_id"] == "a"].sort_values(["rep", "outer_fold"])
    ct = corrected_resampled_t(rows["c_harrell"], 120.0, 30.0)
    assert one["c_fold_mean"] == pytest.approx(ct.estimate)
    assert (one["ci95_low"], one["ci95_high"]) == pytest.approx(ct.ci95)
    assert one["c_w"] == pytest.approx(cw_all(table, "a"))
    two = arm_interval(table, ["b", "c"])
    mean_c = (
        table[table["mask_id"].isin(["b", "c"])]
        .groupby(["rep", "outer_fold"])["c_harrell"]
        .mean()
    )
    assert two["c_fold_mean"] == pytest.approx(mean_c.mean())
    assert two["c_w"] == pytest.approx((cw_all(table, "b") + cw_all(table, "c")) / 2)
    assert two["n_masks"] == 2 and two["n_folds"] == 10
    with pytest.raises(ValueError, match="same folds"):
        arm_interval(
            table[~((table["mask_id"] == "c") & (table["rep"] == 2))], ["b", "c"]
        )


def test_calibration_by_bin_averages_the_repetitions() -> None:
    groups = pd.DataFrame(
        {
            "arm": ["x"] * 4,
            "masks": ["none"] * 4,
            "rep": [1, 1, 2, 2],
            "bin": [0, 1, 0, 1],
            "pred_risk": [0.1, 0.5, 0.2, 0.7],
            "obs_risk": [0.0, 0.4, 0.2, 0.8],
        }
    )
    out = calibration_by_bin(groups).set_index("bin")
    assert out.loc[0, "pred_risk"] == pytest.approx(0.15)
    assert out.loc[1, "obs_risk"] == pytest.approx(0.6)
    assert (out.loc[1, "obs_min"], out.loc[1, "obs_max"]) == (0.4, 0.8)
    assert (out["n_reps"] == 2).all()


# -----------------------------------------------------------------------------
# Cohort report: pure functions.
# -----------------------------------------------------------------------------


def _flow_tables() -> dict[str, Any]:
    # RIDs 1-20: 1-4 CN, 5-6 AD, 7-20 MCI (7-12 EMCI, 13-20 LMCI).
    dx = pd.Series(
        ["CN"] * 4 + ["AD"] * 2 + ["EMCI"] * 6 + ["LMCI"] * 8,
        index=pd.Index(range(1, 21), name="RID"),
    )
    somascan = pd.DataFrame(
        {
            "RID": list(range(1, 21)) + [7],
            "visit": ["bl"] * 18 + ["m24", "m24", "m48"],
        }
    )  # RIDs 19 and 20 only have a later sample; RID 7 has two samples.
    mci_bl = list(range(7, 19))
    n403 = pd.DataFrame(
        {
            "RID": mci_bl,
            "event": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            "time_to_event_days": [
                300,
                500,
                900,
                1200,
                800,
                1500,
                2000,
                100,
                0,
                0,
                700,
                400,
            ],
        }
    )
    keep = (n403["event"] == 1) | (n403["time_to_event_days"] >= 730)
    n339 = n403[keep].reset_index(drop=True)
    slopes = pd.DataFrame(
        {
            "RID": list(range(7, 21)),
            "valid": [True] * 12 + [False, True],
            "in_main_cohort": [r in set(n339["RID"]) for r in range(7, 21)],
        }
    )
    slopes.loc[slopes["RID"] == 8, "valid"] = False
    return {
        "dx": dx,
        "somascan": somascan,
        "n403": n403,
        "n339": n339,
        "slopes": slopes,
    }


def test_cohort_flow_counts() -> None:
    t = _flow_tables()
    c = cohort_flow_counts(
        t["somascan"],
        t["dx"],
        t["n403"],
        t["n339"],
        t["slopes"],
        allowed_dx=["EMCI", "LMCI"],
        baseline_code="bl",
        min_followup_days=730,
    )
    assert (c["samples"], c["participants"], c["cn"], c["ad"]) == (21, 20, 4, 2)
    assert (c["mci"], c["mci_emci"], c["mci_lmci"], c["mci_without_bl"]) == (
        14,
        6,
        8,
        2,
    )
    assert (c["n403"], c["n403_events"]) == (12, 5)
    assert (c["dropped_short"], c["dropped_no_followup"]) == (4, 2)
    assert (c["n339"], c["n339_events"], c["n339_censored"]) == (8, 5, 3)
    assert (c["extended"], c["decline_extended"]) == (14, 12)
    assert c["decline_main"] == 7 and c["decline_main_invalid"] == 1
    bad = t["n403"].iloc[:-1]
    with pytest.raises(ValueError, match="403"):
        cohort_flow_counts(
            t["somascan"],
            t["dx"],
            bad,
            t["n339"],
            t["slopes"],
            allowed_dx=["EMCI", "LMCI"],
            baseline_code="bl",
            min_followup_days=730,
        )


def test_km_number_at_risk_and_logrank_match_sksurv() -> None:
    rng = np.random.default_rng(5)
    time = np.round(rng.exponential(900.0, size=120)) + 1
    event = rng.random(120) < 0.6
    group = rng.random(120) < 0.5
    km = km_curve(time, event)
    x, y, ci = kaplan_meier_estimator(event, time, conf_type="log-log")
    np.testing.assert_array_equal(km.time, x)
    np.testing.assert_array_equal(km.survival, y)
    np.testing.assert_array_equal(km.low, ci[0])
    assert survival_at(km, 0.0) == 1.0
    assert survival_at(km, float(x[3])) == float(y[3])
    assert number_at_risk(time, [0, 365]) == [120, int((time >= 365).sum())]
    chi2, p = logrank(time, event, group.astype(int))
    direct = compare_survival(make_structured_target(event, time), group.astype(int))
    assert (chi2, p) == pytest.approx(direct)


def test_table1_statistics_match_scipy() -> None:
    rng = np.random.default_rng(7)
    data = pd.DataFrame(
        {
            "event": np.repeat([1, 0], 50),
            "age": np.r_[rng.normal(74, 6, 50), rng.normal(71, 6, 50)],
            "female": rng.integers(0, 2, 100),
            "rare": np.r_[np.ones(3), np.zeros(97)].astype(int),
            "apoe4": rng.integers(0, 3, 100).astype(float),
        }
    )
    data.loc[4, "age"] = np.nan
    variables = [
        {"column": "age", "label": "Edad", "kind": "continuous", "decimals": 1},
        {"column": "female", "label": "Mujeres", "kind": "binary", "value": 1},
        {"column": "rare", "label": "Raro", "kind": "binary", "value": 1},
        {
            "column": "apoe4",
            "label": "APOE4",
            "kind": "categorical",
            "levels": [0.0, 1.0, 2.0],
        },
    ]
    out = table1(data, "event", variables, {1: "Convierten", 0: "Censurados"})
    age = out[out["variable"] == "Edad"].iloc[0]
    conv = data.loc[data["event"] == 1, "age"].dropna()
    cens = data.loc[data["event"] == 0, "age"].dropna()
    assert age["p"] == pytest.approx(stats.mannwhitneyu(conv, cens).pvalue)
    assert age["n"] == 99
    female = out[out["variable"] == "Mujeres"].iloc[0]
    tab = pd.crosstab(data["female"], data["event"])
    assert female["p"] == pytest.approx(stats.chi2_contingency(tab)[1])
    assert female["test"] == "χ²"
    rare = out[out["variable"] == "Raro"].iloc[0]
    assert rare["test"] == "Fisher"
    assert rare["p"] == pytest.approx(
        stats.fisher_exact(pd.crosstab(data["rare"], data["event"]))[1]
    )
    apoe = out[out["variable"] == "APOE4"]
    assert len(apoe) == 3 and apoe["p"].notna().sum() == 1
    tab3 = pd.crosstab(data["apoe4"], data["event"])
    assert apoe.iloc[0]["p"] == pytest.approx(stats.chi2_contingency(tab3)[1])
    n_f = int((data.loc[data["event"] == 1, "female"] == 1).sum())
    assert female["Convierten"].startswith(f"{n_f} (")


# -----------------------------------------------------------------------------
# The result-figures script on synthetic tables.
# -----------------------------------------------------------------------------

RIDS = np.arange(700001, 700151)


def _write_base(path: Path, passed: bool) -> Path:
    text = f"preregistration:\n  g0_passed: {str(passed).lower()}\n"
    path.write_text(text, encoding="utf-8")
    return path


def _results_project(root: Path, gate_open: bool) -> tuple[Any, Path, dict]:
    tables_dir = root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    perms = {f"perm_s{r:04d}": 0.70 for r in range(1, 4)}
    coexp = {f"coexp_v{v:02d}": 0.73 for v in range(1, 3)}
    fold = {
        "pae_cox": _fold_table({"expert_tau1": 0.72, **perms, **coexp}, seed=1),
        "pc1_cox": _fold_table({"expert_tau1": 0.70, **perms}, seed=2),
        "coxnet": _fold_table({"none": 0.75}, seed=3),
        "clinical_full": _fold_table({"none": 0.82}, seed=4),
    }
    rand = {
        "h1_pae_cox": randomization_test(
            fold["pae_cox"], "expert_tau1", list(perms), [1, 2]
        ).summary(),
        "h1_pc1_cox": randomization_test(
            fold["pc1_cox"], "expert_tau1", list(perms), [1]
        ).summary(),
    }
    primary = pd.DataFrame(
        [
            {
                "contrast": name,
                "d_bar": 0.01,
                "ci90_low": -0.01,
                "ci90_high": 0.03,
                "ci95_low": -0.02,
                "ci95_high": 0.04,
                **rand.get(name, {}),
            }
            for name in ("h1_pae_cox", "h1_pc1_cox", "h3")
        ]
    )
    primary.to_csv(tables_dir / "primary.csv", index=False)
    secondary = pd.DataFrame(
        [
            {
                "hypothesis": "H2",
                "d_bar": 0.005,
                "ci90_low": -0.01,
                "ci90_high": 0.02,
                "ci95_low": -0.015,
                "ci95_high": 0.025,
            }
        ]
    )
    secondary.to_csv(tables_dir / "secondary.csv", index=False)
    arms = [
        ("clinical_full", "none"),
        ("coxnet", "none"),
        ("pae_cox", "expert_tau1"),
        ("pae_cox", "permuted"),
        ("pae_cox", "coexp"),
        ("pc1_cox", "expert_tau1"),
    ]
    pd.DataFrame(
        [
            {
                "arm": a,
                "masks": m,
                "uno_c_mean": 0.7,
                "cal_slope_mean": 0.9,
                "cal_intercept_mean": -0.1,
            }
            for a, m in arms
        ]
    ).to_csv(tables_dir / "metrics.csv", index=False)
    cal = []
    for arm, masks in (("coxnet", "none"), ("pae_cox", "expert_tau1")):
        for rep in (1, 2):
            for b in range(10):
                cal.append(
                    {
                        "arm": arm,
                        "masks": masks,
                        "rep": rep,
                        "bin": b,
                        "pred_risk": 0.05 + 0.09 * b,
                        "obs_risk": 0.04 + 0.09 * b,
                    }
                )
    pd.DataFrame(cal).to_csv(tables_dir / "cal.csv", index=False)
    rng = np.random.default_rng(9)
    nodes = pd.DataFrame(
        {
            "mask_id": ["expert_tau1"] * 50 + ["perm_s0001"] * 50 + ["coexp_v01"] * 50,
            "kind": ["expert"] * 50 + ["perm"] * 50 + ["coexp"] * 50,
            "S": np.r_[rng.uniform(0.4, 1, 100), rng.uniform(0.9, 1, 50)],
        }
    )
    nodes.to_parquet(tables_dir / "nodes.parquet")
    pd.DataFrame(
        {
            "mask_id": ["expert_tau1"] + [f"perm_s{r:04d}" for r in range(1, 10)],
            "kind": ["expert"] + ["perm"] * 9,
            "T": rng.normal(scale=0.01, size=10),
            "p_h4": [0.5] + [np.nan] * 9,
        }
    ).to_csv(tables_dir / "masks.csv", index=False)

    real = OmegaConf.load(ROOT / "configs" / "results_figures.yaml")
    block = OmegaConf.to_container(real["results_figures"], resolve=False)
    assert isinstance(block, dict)
    block.update(
        {
            "reps": [1, 2],
            "n_permutations": 3,
            "n_coexp_versions": 2,
            "tables": {
                "primary": str(tables_dir / "primary.csv"),
                "secondary": str(tables_dir / "secondary.csv"),
                "secondary_metrics": str(tables_dir / "metrics.csv"),
                "calibration": str(tables_dir / "cal.csv"),
                "stability_nodes": str(tables_dir / "nodes.parquet"),
                "stability_masks": str(tables_dir / "masks.csv"),
            },
            "forest": [
                {
                    "source": "primary",
                    "key": "h1_pae_cox",
                    "role": "decides",
                    "label": "uno",
                },
                {
                    "source": "secondary",
                    "key": "H2",
                    "role": "secondary",
                    "label": "dos",
                },
            ],
            "randomization": [
                {
                    "arm": "pae_cox",
                    "contrast": "h1_pae_cox",
                    "reps": [1, 2],
                    "n_controls": 3,
                    "title": "a",
                },
                {
                    "arm": "pc1_cox",
                    "contrast": "h1_pc1_cox",
                    "reps": [1],
                    "n_controls": 3,
                    "title": "b",
                },
            ],
            "arms": [
                {
                    "arm": a,
                    "masks": [m] if m in ("none", "expert_tau1") else m,
                    "group": "none",
                }
                for a, m in arms
            ],
            "calibration_arms": [["coxnet", "none"], ["pae_cox", "expert_tau1"]],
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
                    "predictions_dir": str(root / "p"),
                    "fold_tables_dir": str(root / "f"),
                    "nested_cv_checkpoint_dir": str(root / "c"),
                }
            },
            "results_figures": block,
        }
    )
    return cfg, _write_base(root / f"base_{gate_open}.yaml", gate_open), fold


def test_results_figures_script_on_synthetic_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script("results_figures_script", "10_results_figures.py")
    calls: list[str] = []

    def fake_load(cfg: object, *, with_proteomics: bool, base_yaml: Path | None = None):
        calls.append(f"load:{with_proteomics}")
        return make_cohort_data(
            RIDS,
            np.full(RIDS.size, 900.0),
            np.zeros(RIDS.size),
            pd.DataFrame(index=RIDS),
        )

    cfg, base, fold = _results_project(tmp_path / "closed", gate_open=False)
    monkeypatch.setattr(script, "load_cohort_data", fake_load)
    monkeypatch.setattr(
        script, "verify_store", lambda store, arm, labels: calls.append(f"verify:{arm}")
    )
    monkeypatch.setattr(script, "read_fold_table", lambda store, arm: fold[arm])
    with pytest.raises(G0NotPassedError):
        script.run_results_figures(cfg, base_yaml=base)
    assert not calls and not (tmp_path / "closed" / "out").exists()

    cfg, base, fold = _results_project(tmp_path / "open", gate_open=True)
    monkeypatch.setattr(script, "read_fold_table", lambda store, arm: fold[arm])
    result = script.run_results_figures(cfg, base_yaml=base)
    assert calls[0] == "load:False"  # labels only, never the proteome
    assert {c for c in calls if c.startswith("verify:")} == {
        f"verify:{a}" for a in fold
    }
    out = tmp_path / "open" / "out"
    names = {p.name for p in out.iterdir()}
    assert names == {
        "stage7_forest_v1.pdf",
        "stage7_randomization_v1.pdf",
        "stage7_stability_v1.pdf",
        "stage7_cw_arms_v1.pdf",
        "stage7_calibration_v1.pdf",
        "cw_arms_ci.csv",
        "cw_arms_ci.tex",
        "results_figures.txt",
    }
    cw = pd.read_csv(out / "cw_arms_ci.csv")
    assert len(cw) == 6
    expert = cw[(cw["arm"] == "pae_cox") & (cw["masks"] == "expert_tau1")].iloc[0]
    assert expert["c_w"] == pytest.approx(cw_all(fold["pae_cox"], "expert_tau1"))
    assert result["randomization"][1]["result"].n_controls == 3
    for path in out.iterdir():
        if path.suffix in (".csv", ".tex", ".txt"):
            text = path.read_text(encoding="utf-8")
            assert not [r for r in RIDS if re.search(rf"(?<!\d){r}(?!\d)", text)]
    # A stored randomization test that the fold tables do not reproduce stops it.
    primary_path = tmp_path / "open" / "tables" / "primary.csv"
    primary = pd.read_csv(primary_path)
    primary.loc[0, "rand_p"] = 0.123
    primary.to_csv(primary_path, index=False)
    with pytest.raises(RuntimeError, match="rand_p"):
        script.run_results_figures(cfg, base_yaml=base)


# -----------------------------------------------------------------------------
# Real outputs (skip without them).
# -----------------------------------------------------------------------------


def test_real_results_figures_outputs() -> None:
    log = ROOT / "reports" / "logs" / "results_figures.txt"
    table = ROOT / "reports" / "tables" / "cw_arms_ci.csv"
    if not (log.exists() and table.exists()):
        pytest.skip("Result figures not generated yet.")
    text = log.read_text(encoding="utf-8")
    assert text.count("= primary contrasts: OK") == 2
    for name in ("forest", "randomization", "stability", "cw_arms", "calibration"):
        assert (ROOT / "reports" / "figures" / f"stage7_{name}_v1.pdf").exists()
    cw = pd.read_csv(table)
    assert len(cw) == 14 and (cw["n_folds"] == 25).all()
    assert (cw["ci95_low"] < cw["c_fold_mean"]).all()
    assert (cw["c_fold_mean"] < cw["ci95_high"]).all()
    assert (cw["c_fold_mean"] - cw["c_w"]).abs().max() < 0.005
    arms = pd.read_csv(ROOT / "reports" / "tables" / "primary_contrasts_arms.csv")
    merged = cw.merge(arms, on=["arm", "masks"], suffixes=("", "_71"))
    assert len(merged) == 13
    assert np.allclose(merged["c_w"], merged["c_w_71"], atol=1e-12)


def test_real_cohort_figures_outputs() -> None:
    log = ROOT / "reports" / "logs" / "cohort_figures.txt"
    if not log.exists():
        pytest.skip("Cohort figures not generated yet.")
    text = log.read_text(encoding="utf-8")
    assert text.count("MATCH") == 8 and "DIFF" not in text
    for key, value in (
        ("participants", 735),
        ("mci", 417),
        ("n403", 403),
        ("n339", 339),
        ("decline_main", 336),
        ("decline_extended", 386),
    ):
        assert re.search(rf"^\s+{key}\s+{value}$", text, re.MULTILINE), key
    table = pd.read_csv(ROOT / "reports" / "tables" / "table1_cohort.csv")
    abeta = table[table["variable"].str.contains("beta", regex=False)].iloc[0]
    assert abeta["n"] == 339  # clipped at 1,700 pg/mL (ADR-0018): none missing
    assert table["test"].isin(["Mann–Whitney", "χ²", "Fisher"]).sum() >= 13
