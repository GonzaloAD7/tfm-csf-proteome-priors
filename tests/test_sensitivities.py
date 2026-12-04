"""Tests of ``scripts/08d_sensitivities.py`` (Δ_bio⊥).

Synthetic stores written like those of ``tests/test_contrasts.py`` (never
real data): the main analysis's ``pae_cox`` and ``pc1_cox`` over two
repetitions, the primary-contrast tables computed from them by
``scripts/08_run_ablation.py``, and the variant stores ``<arm>__nopc1``
(repetition 1, other risks) with the H1 quantities that the ``pc1_cox`` arm
run stores (``pc1_cox_h1`` of ``scripts/04_train_baselines.py``). The script
refuses to run with Gate G0 closed, loads the labels only, checks the stores
and its cross-checks before computing anything, and writes aggregates only.
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from tests.test_contrasts import _folds, _labels, _write_base, _write_store
from tests.test_contrasts import _project as _ablation_project
from tests.test_contrasts import _script as _ablation_script
from tests.test_coxnet import _load_script as _load_baselines
from tfm.evaluation.statistical import corrected_resampled_t, randomization_p
from tfm.training.nested_cv import (
    G0NotPassedError,
    PredictionStore,
    make_cohort_data,
    read_fold_table,
)

ROOT = Path(__file__).resolve().parents[1]
#: Controls of every H1 contrast and R of pae_cox's randomization.
N_PERM = 3
#: R of pc1_cox's randomization (the primary contrasts ran it on repetition 1
#: with R = 5 in the synthetic project of tests/test_contrasts.py).
N_RAND = 5
VARIANT = "nopc1"
OUTPUTS = {
    "sensitivities_preregistered.csv",
    "sensitivities_preregistered_folds.csv",
    "sensitivities_preregistered.md",
    "sensitivities_preregistered.tex",
    "sensitivities_preregistered.txt",
}


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sensitivities", ROOT / "scripts" / "08d_sensitivities.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _loader(labels: pd.DataFrame, calls: list[bool]) -> Callable[..., Any]:
    """``load_cohort_data`` on the synthetic labels, recording each call."""

    def fake_load(cfg: Any, *, with_proteomics: bool, base_yaml: Any = None) -> Any:
        calls.append(with_proteomics)
        return make_cohort_data(
            labels.index.to_numpy(),
            labels["time"].to_numpy(),
            labels["event"].to_numpy(),
            pd.DataFrame(index=labels.index),
        )

    return fake_load


def _patch_meta(pred_dir: Path, name: str, **changes: Any) -> None:
    """Set top-level keys (``arm_config``, ``store_name``) or, with an
    ``identity`` mapping, identity keys of a store's metadata."""
    path = pred_dir / f"{name}.meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if key == "identity":
            meta["identity"].update(value)
        else:
            meta[key] = value
    path.write_text(json.dumps(meta), encoding="utf-8")


def _write_variant(
    root: Path, arm: str, labels: pd.DataFrame, reps: list[int], extra: list[str]
) -> None:
    """The ``<arm>__nopc1`` store: repetition(s) ``reps``, the expert mask and
    the masks its contrast needs (+ ``extra``), with other risks."""
    n_masks = N_PERM if arm == "pae_cox" else max(N_PERM, N_RAND)
    masks = {"expert_tau1": 1.2 if arm == "pae_cox" else 0.6}
    masks.update({f"perm_s{r:04d}": 0.3 for r in range(1, n_masks + 1)})
    masks.update({m: 0.3 for m in extra})
    folds = _folds([1, 2])
    name = f"{arm}__{VARIANT}"
    _write_store(
        root / "predictions",
        root / "folds",
        name,
        labels,
        {r: folds[r] for r in reps},
        masks,
    )
    _patch_meta(
        root / "predictions",
        name,
        store_name=name,
        identity={"arm": arm, "remove_pc1": True},
        arm_config=_arm_config(arm, variant=True),
    )


def _arm_config(arm: str, *, variant: bool) -> dict[str, Any]:
    if arm == "pae_cox":
        return {
            "masks": {"coexp": not variant, "expert": "expert_tau1"},
            "n_trials": 20,
        }
    return {"n_dense": 16, "alphas": [0.1, 1.0]}


def _project(
    root: Path, gate_open: bool, monkeypatch: pytest.MonkeyPatch
) -> tuple[DictConfig, Path, pd.DataFrame]:
    """Main stores, the primary-contrast tables, the variant stores, the
    stored pc1_cox quantities and the config of the script."""
    cfg71, base_open, labels = _ablation_project(root, gate_open=True)
    ablation = _ablation_script()
    monkeypatch.setattr(ablation, "load_cohort_data", _loader(labels, []))
    ablation.run_ablation(cfg71, base_yaml=base_open)  # writes root/out/*
    pred_dir = root / "predictions"
    for arm in ("pae_cox", "pc1_cox"):
        _patch_meta(pred_dir, arm, arm_config=_arm_config(arm, variant=False))
        _write_variant(root, arm, labels, [1], [])

    store = PredictionStore(pred_dir, root / "folds")
    baselines = _load_baselines(monkeypatch)
    h1 = baselines.pc1_cox_h1(
        read_fold_table(store, f"pc1_cox__{VARIANT}"),
        "expert_tau1",
        N_PERM,
        randomization_rep=1,
    )
    h1_path = root / "tables" / f"pc1_cox__{VARIANT}_h1.csv"
    h1_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([h1], columns=list(baselines.PC1_H1_COLUMNS)).to_csv(
        h1_path, index=False, lineterminator="\n"
    )

    real = OmegaConf.load(ROOT / "configs" / "experiment" / "sensitivities.yaml")
    block = OmegaConf.to_container(real["sensitivities"], resolve=False)
    assert isinstance(block, dict)
    contrasts = block["contrasts"]
    assert [c["arm"] for c in contrasts] == ["pae_cox", "pc1_cox"]
    block.update(
        {
            "n_boot": 100,
            "n_permutations": N_PERM,
            "contrasts": [
                {**contrasts[0], "randomization_permutations": N_PERM},
                {
                    **contrasts[1],
                    "randomization_permutations": N_RAND,
                    "stored_h1": str(h1_path),
                },
            ],
            "primary_table": str(root / "out" / "primary_contrasts.csv"),
            "primary_folds": str(root / "out" / "primary_contrasts_folds.csv"),
            "outputs": {
                key: str(root / "out_sens" / Path(str(value)).name)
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
                    "fold_tables_dir": str(root / "folds"),
                    "nested_cv_checkpoint_dir": str(root / "ckpt"),
                }
            },
            "sensitivities": block,
        }
    )
    base = _write_base(root / f"base_08d_{gate_open}.yaml", gate_open)
    return cfg, base, labels


# -----------------------------------------------------------------------------
# Pure helpers.
# -----------------------------------------------------------------------------


def test_helpers() -> None:
    script = _script()
    assert script.config_differences(
        {"a": {"b": 1}, "c": 2, "l": [1, 2]},
        {"a": {"b": 1}, "c": 3, "d": 4, "l": [1, 2]},
    ) == ["c", "d"]
    assert script.parse_reps("1+2+3") == [1, 2, 3]
    assert script.parse_reps(1.0) == [1] and script.parse_reps("1") == [1]
    assert script.reps_label([3, 1]) == "1+3"
    assert script.variant_store("pae_cox", "nopc1") == "pae_cox__nopc1"
    # J = 5 against J = 25 at the cohort's fold sizes: ~1.55 times as wide.
    factor = script.width_factor(5, 25, 271.2, 67.8)
    assert 1.5 < factor < 1.6
    assert script.width_factor(25, 25, 271.2, 67.8) == pytest.approx(1.0)
    d = np.random.default_rng(0).normal(size=25)
    wide = corrected_resampled_t(d[:5] / d[:5].std(ddof=1), 271.2, 67.8)
    narrow = corrected_resampled_t(d / d.std(ddof=1), 271.2, 67.8)
    ratio = (wide.ci90[1] - wide.ci90[0]) / (narrow.ci90[1] - narrow.ci90[0])
    assert ratio == pytest.approx(factor, rel=1e-10)


# -----------------------------------------------------------------------------
# The script.
# -----------------------------------------------------------------------------


def test_script_on_synthetic_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate closed: nothing read or written. Open: per arm, the primary row and
    repetition 1 with and without the PC1, recomputed here independently;
    the cross-checks pass; labels only; no patient identifier anywhere."""
    script = _script()
    calls: list[bool] = []

    cfg, base, labels = _project(tmp_path / "closed", False, monkeypatch)
    monkeypatch.setattr(script, "load_cohort_data", _loader(labels, calls))
    with pytest.raises(G0NotPassedError):
        script.run_sensitivities(cfg, base_yaml=base)
    assert not calls and not (tmp_path / "closed" / "out_sens").exists()

    root = tmp_path / "open"
    cfg, base, labels = _project(root, True, monkeypatch)
    monkeypatch.setattr(script, "load_cohort_data", _loader(labels, calls))
    result = script.run_sensitivities(cfg, base_yaml=base)
    assert calls == [False]  # labels only, never the proteome
    table = result["table"].set_index(["contrast", "analysis"])
    assert list(table.index) == [
        ("h1_pae_cox", "primary"),
        ("h1_pae_cox", "main"),
        ("h1_pae_cox", VARIANT),
        ("h1_pc1_cox", "primary"),
        ("h1_pc1_cox", "main"),
        ("h1_pc1_cox", VARIANT),
    ]
    assert list(table["remove_pc1"]) == [False, False, True] * 2
    assert list(table["n_folds"]) == [10, 5, 5] * 2
    assert list(table["store"]) == [
        "pae_cox",
        "pae_cox",
        "pae_cox__nopc1",
        "pc1_cox",
        "pc1_cox",
        "pc1_cox__nopc1",
    ]
    assert (table.xs("main", level="analysis")["df"] == 4).all()
    assert list(table["rand_n_controls"]) == [3, 3, 3, 5, 5, 5]

    # The primary-contrast rows are quoted unchanged.
    primary = pd.read_csv(root / "out" / "primary_contrasts.csv").set_index("contrast")
    for name in ("h1_pae_cox", "h1_pc1_cox"):
        for key in ("d_bar", "ci90_low", "ci95_high", "rand_p"):
            assert table.loc[(name, "primary"), key] == primary.loc[name, key]
    # Repetition 1 of the main analysis: the primary per-fold differences.
    folds71 = pd.read_csv(root / "out" / "primary_contrasts_folds.csv")
    d71 = folds71[(folds71["contrast"] == "h1_pae_cox") & (folds71["rep"] == 1)]
    ct = corrected_resampled_t(d71["d"].to_numpy(), 96.0, 24.0)
    assert table.loc[("h1_pae_cox", "main"), "d_bar"] == pytest.approx(ct.estimate)
    # The variant, recomputed from its fold table.
    store = PredictionStore(root / "predictions", root / "folds")
    variant = read_fold_table(store, f"pae_cox__{VARIANT}").set_index("outer_fold")
    expert = variant[variant["mask_id"] == "expert_tau1"]["c_harrell"].sort_index()
    perms = variant[variant["mask_id"].str.startswith("perm_")]
    d = expert - perms.groupby(level=0)["c_harrell"].mean()
    n_train = float(variant["n_train"].mean())
    n_test = float(variant["n_test"].mean())
    ct = corrected_resampled_t(d.to_numpy(), n_train, n_test)
    row = table.loc[("h1_pae_cox", VARIANT)]
    assert row["d_bar"] == pytest.approx(ct.estimate, abs=1e-12)
    assert row["ci90_low"] == pytest.approx(ct.ci90[0], abs=1e-12)
    assert row["ci95_high"] == pytest.approx(ct.ci95[1], abs=1e-12)
    # pc1_cox: randomization over repetition 1 with R = 5.
    pc1 = read_fold_table(store, f"pc1_cox__{VARIANT}")
    sums = pc1.groupby("mask_id")[["n_concordant", "n_comparable"]].sum()
    cw = sums["n_concordant"] / sums["n_comparable"]
    p = randomization_p(float(cw["expert_tau1"]), cw.drop("expert_tau1").to_numpy())
    assert table.loc[("h1_pc1_cox", VARIANT), "rand_p"] == pytest.approx(p)
    assert table.loc[("h1_pc1_cox", "main"), "rand_p"] == pytest.approx(
        primary.loc["h1_pc1_cox", "rand_p"]
    )

    out = root / "out_sens"
    assert {p.name for p in out.iterdir()} == OUTPUTS
    assert len(result["folds"]) == 2 * 2 * 5
    log = (out / "sensitivities_preregistered.txt").read_text(encoding="utf-8")
    checks = 2 + len(script.RANDOMIZATION_KEYS) + len(script.STORED_H1_PAIRS)
    assert log.count("MATCH") == checks and "DIFFER" not in log
    assert "except ['masks.coexp'] (declared)" in log
    tex = (out / "sensitivities_preregistered.tex").read_text(encoding="utf-8")
    assert "Repetición 1, sin PC1" in tex and r"\multicolumn{8}" in tex
    # The permuted C_w of a row is the mean over the masks of the test it
    # shows: pc1_cox's repetition-1 rows show only the randomization test.
    data_lines = [
        line.split(" & ")
        for line in tex.splitlines()
        if " & " in line and line.endswith("\\\\") and not line.startswith("Análisis")
    ]
    assert len(data_lines) == len(table)
    for (name, analysis), cells in zip(table.index, data_lines, strict=True):
        row = table.loc[(name, analysis)]
        only_rand = name == "h1_pc1_cox" and analysis != "primary"
        expected = row["rand_controls_mean"] if only_rand else row["c_w_b"]
        assert cells[2] == script._num(float(expected))
        assert (cells[3] == "---") == only_rand
    variant_row = table.loc[("h1_pc1_cox", VARIANT)]
    assert script._num(float(variant_row["rand_controls_mean"])) != script._num(
        float(variant_row["c_w_b"])
    )  # R = 5 and 3 controls: the check can tell the two means apart
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8")
        found = [r for r in labels.index if re.search(rf"(?<![\d.]){r}(?![\d.])", text)]
        assert not found, path.name


def _tamper_fold_table(root: Path) -> None:
    path = root / "folds" / f"pae_cox__{VARIANT}.csv"
    table = pd.read_csv(path)
    table.loc[0, "n_concordant"] += 1.0
    table.to_csv(path, index=False, lineterminator="\n")


def _no_pc1_removal(root: Path) -> None:
    _patch_meta(
        root / "predictions", f"pc1_cox__{VARIANT}", identity={"remove_pc1": False}
    )


def _other_data(root: Path) -> None:
    _patch_meta(
        root / "predictions",
        f"pae_cox__{VARIANT}",
        identity={"data_fingerprint": "e" * 64},
    )


def _other_settings(root: Path) -> None:
    config = _arm_config("pae_cox", variant=True) | {"n_trials": 10}
    _patch_meta(root / "predictions", f"pae_cox__{VARIANT}", arm_config=config)


def _other_seeds(root: Path) -> None:
    _patch_meta(root / "predictions", f"pae_cox__{VARIANT}", identity={"seeds": [0]})


def _two_repetitions(root: Path) -> None:
    _write_variant(root, "pae_cox", _labels(), [1, 2], [])


def _extra_mask(root: Path) -> None:
    _write_variant(root, "pae_cox", _labels(), [1], ["coexp_v01"])


def _stored_h1_differs(root: Path) -> None:
    path = root / "tables" / f"pc1_cox__{VARIANT}_h1.csv"
    stored = pd.read_csv(path)
    stored.loc[0, "d_bar"] += 1e-6
    stored.to_csv(path, index=False, lineterminator="\n")


def _primary_differs(root: Path) -> None:
    path = root / "out" / "primary_contrasts_folds.csv"
    folds = pd.read_csv(path)
    first = folds.index[(folds["contrast"] == "h1_pae_cox") & (folds["rep"] == 1)][0]
    folds.loc[first, "c_a"] += 1e-6
    folds.to_csv(path, index=False, lineterminator="\n")


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_tamper_fold_table, "pair counts"),
        (_no_pc1_removal, "remove_pc1"),
        (_other_data, "data_fingerprint"),
        (_other_settings, "arm settings"),
        (_other_seeds, "seeds"),
        (_two_repetitions, "holds repetitions"),
        (_extra_mask, "masks"),
        (_stored_h1_differs, "d_bar"),
        (_primary_differs, "primary contrasts"),
    ],
)
def test_failed_checks_stop_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate: Callable[[Path], None],
    match: str,
) -> None:
    """A store that disagrees with its predictions, a variant store that is
    not comparable with its main store, or a cross-check that fails stops the
    run before any output is written."""
    script = _script()
    cfg, base, labels = _project(tmp_path, True, monkeypatch)
    monkeypatch.setattr(script, "load_cohort_data", _loader(labels, []))
    mutate(tmp_path)
    with pytest.raises(RuntimeError, match=match):
        script.run_sensitivities(cfg, base_yaml=base)
    assert not (tmp_path / "out_sens").exists()


# -----------------------------------------------------------------------------
# Real run (skipped without the written outputs; aggregates only).
# -----------------------------------------------------------------------------


def test_real_sensitivities_table() -> None:
    """The written table of the real run: per arm, the primary row over the 25
    folds and repetition 1 with and without the PC1 (J = 5, 30 controls),
    pc1_cox's randomization with R = 999."""
    path = ROOT / "reports" / "tables" / "sensitivities_preregistered.csv"
    if not path.exists():
        pytest.skip("sensitivities_preregistered.csv not written yet.")
    table = pd.read_csv(path).set_index(["contrast", "analysis"])
    assert list(table.index) == [
        ("h1_pae_cox", "primary"),
        ("h1_pae_cox", "main"),
        ("h1_pae_cox", VARIANT),
        ("h1_pc1_cox", "primary"),
        ("h1_pc1_cox", "main"),
        ("h1_pc1_cox", VARIANT),
    ]
    assert list(table["n_folds"]) == [25, 5, 5] * 2
    assert list(table["remove_pc1"]) == [False, False, True] * 2
    assert (table["n_masks_b"] == 30).all()
    assert list(table["rand_n_controls"]) == [30, 30, 30, 999, 999, 999]
    assert (table["boot_n"] == 2000).all()
    assert (table["ci95_low"] <= table["ci90_low"]).all()
    assert (table["ci90_high"] <= table["ci95_high"]).all()
