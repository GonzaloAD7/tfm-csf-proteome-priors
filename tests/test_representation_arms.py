"""Tests of the autoencoder and VAE arms (``pae_cox``, ``vae_cox``).

Synthetic cohorts with the synthetic log2 proteome of ``tests/test_coxnet.py``,
small synthetic mask folders laid out like the real ones (``tests/test_pc1_cox.py``)
and tiny models (a few nodes, a few epochs, two Optuna trials), so every run
takes seconds. Assertion messages give counts and aggregates, never RIDs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal

from tests.test_coxnet import _data, _splits, _synthetic_project
from tests.test_nested_cv import _options, _scrambled, _store
from tests.test_pc1_cox import _sha256s, _write_masks
from tfm.models.baselines import COX_RIDGE_ALPHAS
from tfm.models.representation_arms import (
    PERMUTED_TUNING_MASKS,
    PREDICTION_SEEDS,
    PaeMaskSettings,
    PathwayAeCox,
    PathwayAeCoxArm,
    RepresentationArmSettings,
    VaeCoxArm,
    _TuningFit,
    mask_family,
    suggest,
    tune_representation,
)
from tfm.training.nested_cv import (
    Arm,
    CohortData,
    G0NotPassedError,
    PredictionStore,
    read_fold_table,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
)

_ALPHAS = (0.1, 1.0, 10.0)
_SETTINGS = RepresentationArmSettings(
    alphas=_ALPHAS, n_trials=2, n_startup_trials=2, base_seed=42
)
_SURV_TIMES: tuple[float, ...] = (365.0, 730.0)
_SEEDS = [0, 1]


def _pae_cfg() -> dict[str, Any]:
    """A tiny pathway autoencoder config (the real one, shortened)."""
    return {
        "name": "pathway_ae",
        "activation": "identity",
        "non_negative_encoder": False,
        "decoder_normalization": "unit_columns",
        "d_u": 2,
        "l1_lambda": 1e-4,
        "l2_lambda": 1e-5,
        "lr": 1e-2,
        "batch_size": 32,
        "max_epochs": 4,
        "early_stopping_patience": 2,
        "validation_fraction": 0.15,
        "search_space": {
            "lr": {"type": "loguniform", "low": 1e-3, "high": 1e-2},
            "l1_lambda": {"type": "loguniform", "low": 1e-6, "high": 1e-3},
            "l2_lambda": {"type": "loguniform", "low": 1e-8, "high": 1e-3},
            "batch_size": {"type": "categorical", "choices": [32, 64]},
            "d_u": {"type": "categorical", "choices": [2, 3]},
        },
    }


def _vae_cfg() -> dict[str, Any]:
    return {
        "name": "vae",
        "hidden_dim": 8,
        "latent_dim": 2,
        "hidden_activation": "relu",
        "dropout": 0.1,
        "beta": 1.0,
        "kl_warmup_epochs": 1,
        "weight_decay": 1e-5,
        "lr": 1e-2,
        "batch_size": 64,
        "max_epochs": 4,
        "early_stopping_patience": 2,
        "validation_fraction": 0.15,
        "search_space": {
            "latent_dim": {"type": "categorical", "choices": [2, 3]},
            "beta": {"type": "categorical", "choices": [0.1, 1.0]},
            "dropout": {"type": "uniform", "low": 0.0, "high": 0.3},
            "lr": {"type": "loguniform", "low": 1e-3, "high": 1e-2},
            "weight_decay": {"type": "loguniform", "low": 1e-8, "high": 1e-3},
        },
    }


def _pae_arm(tmp: Path, coexp: bool = False) -> PathwayAeCoxArm:
    masks_dir = tmp / "masks"
    if not (masks_dir / "manifest.csv").exists():
        _write_masks(masks_dir, 150, 30, n_perm=3)
    coexp_dir = tmp / "coexp_empty"
    coexp_dir.mkdir(exist_ok=True)
    masks = PaeMaskSettings(
        masks_dir=str(masks_dir),
        permuted_tuning=("perm_s0001", "perm_s0002"),
        coexp_dir=str(coexp_dir) if coexp else None,
        coexp_on_miss="build",
    )
    return PathwayAeCoxArm(_pae_cfg(), masks, _SETTINGS)


def _run(
    tmp: Path,
    arm: Any,
    data: CohortData,
    splits: dict[int, Any],
    mask_ids: Any,
    **kwargs: Any,
) -> PredictionStore:
    store = _store(tmp)
    run_nested_cv(
        arm,
        splits,
        [1],
        data=data,
        store=store,
        options=_options(survival_times=_SURV_TIMES),
        mask_ids=mask_ids,
        seeds=_SEEDS,
        **kwargs,
    )
    return store


# -----------------------------------------------------------------------------
# Settings, families and the search space.
# -----------------------------------------------------------------------------


def test_settings_families_and_config(tmp_path: Path) -> None:
    """Defaults of the design; masks map to their tuning family; the arms'
    configs identify them and are JSON-serializable."""
    default = RepresentationArmSettings()
    assert default.alphas == COX_RIDGE_ALPHAS and default.n_trials == 20
    assert (
        default.tuning_seed == PREDICTION_SEEDS[0] == 0 and len(PREDICTION_SEEDS) == 5
    )
    assert PERMUTED_TUNING_MASKS == ("perm_s0001", "perm_s0002", "perm_s0003")
    for bad in (
        {"alphas": ()},
        {"alphas": (1.0, 1.0)},
        {"n_trials": 0},
        {"tuning_seed": -1},
        {"device": "cuda"},
    ):
        with pytest.raises(ValueError):
            RepresentationArmSettings(**bad)
    assert mask_family("expert_tau1", "expert_tau1") == "expert"
    assert mask_family("perm_s0007", "expert_tau1") == "perm"
    assert mask_family("coexp_v03", "expert_tau1") == "coexp"
    for bad_mask in ("perm_s7", "coexp_v1", "other"):
        with pytest.raises(ValueError):
            mask_family(bad_mask, "expert_tau1")
    with pytest.raises(ValueError):
        PaeMaskSettings(masks_dir=".", permuted_tuning=("expert_tau1",))
    arm = _pae_arm(tmp_path)
    assert isinstance(arm, Arm) and arm.name == "pae_cox"
    bound = arm.for_mask("perm_s0002")
    assert isinstance(bound, Arm) and isinstance(bound, PathwayAeCox)
    assert arm.tuning_group("perm_s0003") == arm.tuning_group("perm_s0001") == "perm"
    json.dumps(arm.config)
    assert "masks_dir" not in json.dumps(arm.config["masks"])  # no machine paths
    vae = VaeCoxArm(_vae_cfg(), _SETTINGS)
    assert isinstance(vae, Arm) and vae.name == "vae_cox"
    json.dumps(vae.config)
    with pytest.raises(RuntimeError, match="needs a mask"):
        arm.fit(None, {}, 0)  # type: ignore[arg-type]


def test_suggest_reads_the_search_space() -> None:
    """Every type of the configs' search spaces is drawn as declared."""
    space = _pae_cfg()["search_space"]
    trial = optuna.trial.FixedTrial(
        {"lr": 0.005, "l1_lambda": 1e-5, "l2_lambda": 1e-6, "batch_size": 64, "d_u": 3}
    )
    assert suggest(trial, space) == {
        "lr": 0.005,
        "l1_lambda": 1e-5,
        "l2_lambda": 1e-6,
        "batch_size": 64,
        "d_u": 3,
    }
    with pytest.raises(ValueError, match="Unknown"):
        suggest(trial, {"lr": {"type": "normal"}})


def test_failed_trials_fall_back_to_the_config() -> None:
    """If every trial's fits diverge, the config's values are used (and said)
    and α is still chosen from the fallback fits."""
    rng = np.random.default_rng(0)
    n = 40
    latents = rng.normal(size=(n, 3))
    event = rng.random(n) < 0.5
    time = rng.uniform(100.0, 2000.0, n)
    from tfm.evaluation.metrics import make_structured_target

    calls: list[dict[str, Any]] = []

    def run_trial(hp: Any) -> list[_TuningFit]:
        calls.append(dict(hp))
        diverged = len(calls) <= 2  # both trials diverge, the fallback does not
        return [
            _TuningFit(
                latents,
                event,
                time,
                latents,
                make_structured_target(event, time),
                float("nan") if diverged else 1.0,
                diverged,
                0.0,
            )
        ]

    params = tune_representation(
        space={"lr": {"type": "loguniform", "low": 1e-3, "high": 1e-2}},
        defaults={"lr": 0.001},
        run_trial=run_trial,
        settings=_SETTINGS,
        sampler_seed=1,
        study_name="fallback",
    )
    assert params["fallback"] is True and params["hp"] == {"lr": 0.001}
    assert params["n_failed_trials"] == 2 and params["best_trial"] == -1
    assert params["alpha"] in _ALPHAS and len(params["inner_c"]) == len(_ALPHAS)


# -----------------------------------------------------------------------------
# Runs on synthetic cohorts.
# -----------------------------------------------------------------------------


def test_pae_arm_no_leakage(tmp_path: Path) -> None:
    """The test fold reaches nothing fitted: changing its proteome or its
    labels leaves the chosen hyperparameters, α, the fit artifacts and the
    inner predictions unchanged; only a changed proteome moves its risks."""
    data, cohort = _data()
    splits = _splits(cohort)
    arm = _pae_arm(tmp_path)
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for label in ("base", "proteome", "labels"):
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        store = _run(
            tmp_path / label, arm, variant, splits, ["expert_tau1"], outer_folds=[0]
        )
        fit = pd.read_parquet(store.artifact_path("pae_cox", "fit"))
        runs[label] = {
            "pred": read_predictions(store, "pae_cox"),
            "inner": read_inner_predictions(store, "pae_cox"),
            "table": read_fold_table(store, "pae_cox"),
            "fit": fit.drop(columns=["seconds"]),
        }
    base = runs["base"]
    for label in ("proteome", "labels"):
        changed = runs[label]
        params = [json.loads(p) for p in changed["table"]["params"]]
        base_params = [json.loads(p) for p in base["table"]["params"]]
        assert params == base_params
        assert_frame_equal(changed["inner"], base["inner"])
        assert_frame_equal(changed["fit"], base["fit"])
    assert_frame_equal(runs["labels"]["pred"], base["pred"])
    assert not np.allclose(runs["proteome"]["pred"]["risk"], base["pred"]["risk"])


def test_equal_budget_across_arms(tmp_path: Path) -> None:
    """Every family and the VAE get the same number of trials per outer fold;
    the permuted family is tuned once on its tuning masks and its
    hyperparameters, α included, are shared by all its masks; the expert mask
    is tuned on itself only."""
    data, cohort = _data()
    splits = _splits(cohort)
    arm = _pae_arm(tmp_path)
    masks = ["expert_tau1", "perm_s0001", "perm_s0002", "perm_s0003"]
    store = _run(tmp_path / "pae", arm, data, splits, masks, outer_folds=[0])
    table = read_fold_table(store, "pae_cox").set_index("mask_id")
    params = {m: json.loads(table.loc[m, "params"]) for m in masks}
    for m in masks:
        assert len(params[m]["trial_values"]) == _SETTINGS.n_trials
    assert params["expert_tau1"]["tuning_masks"] == ["expert_tau1"]
    assert params["expert_tau1"]["n_tuning_fits"] == 2  # one per inner fold
    assert params["perm_s0001"]["tuning_masks"] == ["perm_s0001", "perm_s0002"]
    assert params["perm_s0001"]["n_tuning_fits"] == 2 * 2
    for m in ("perm_s0002", "perm_s0003"):
        assert params[m] == params["perm_s0001"]
    vae_store = _run(
        tmp_path / "vae",
        VaeCoxArm(_vae_cfg(), _SETTINGS),
        data,
        splits,
        ["none"],
        outer_folds=[0],
    )
    vae_params = json.loads(read_fold_table(vae_store, "vae_cox")["params"].iloc[0])
    assert len(vae_params["trial_values"]) == _SETTINGS.n_trials
    assert vae_params["hp"]["batch_size"] == 64  # fixed, not searched
    assert set(vae_params["hp"]) == {
        "latent_dim",
        "beta",
        "dropout",
        "lr",
        "weight_decay",
        "batch_size",
    }


def test_seed_average_within_mask_only(tmp_path: Path) -> None:
    """The stored risk of a mask is the mean of its own seeds' risks (never of
    other masks'); seeds change the fit; the autoencoder's weights outside
    the mask stay exactly 0 in every fit; the expert mask stores its
    head's coefficients."""
    data, cohort = _data()
    splits = _splits(cohort)
    arm = _pae_arm(tmp_path)
    masks = ["expert_tau1", "perm_s0001"]
    store = _run(tmp_path / "run", arm, data, splits, masks, outer_folds=[0])
    pred = read_predictions(store, "pae_cox")
    for mask in masks:
        rows = pred[pred["mask_id"] == mask].pivot(
            index="RID", columns="seed", values="risk"
        )
        np.testing.assert_allclose(rows[-1], rows[_SEEDS].mean(axis=1), atol=1e-12)
        assert not np.allclose(rows[0], rows[1])
    by_mask = pred[pred["seed"] == -1].pivot(
        index="RID", columns="mask_id", values="risk"
    )
    assert not np.allclose(by_mask["expert_tau1"], by_mask["perm_s0001"])
    fit = pd.read_parquet(store.artifact_path("pae_cox", "fit"))
    assert len(fit) == len(masks) * len(_SEEDS)
    assert (fit["max_abs_outside_mask"] == 0.0).all()
    assert fit["near_zero_share"].between(0.0, 1.0).all()
    coef = pd.read_parquet(store.artifact_path("pae_cox", "coef"))
    assert set(coef["mask_id"]) == {"expert_tau1"}
    assert set(coef["kind"]) == {"node", "dense"}
    surv = pred[[c for c in pred.columns if c.startswith("surv_")]].to_numpy()
    assert np.isfinite(surv).all() and (surv >= 0).all() and (surv <= 1).all()


def test_coexp_family_uses_fold_masks(tmp_path: Path) -> None:
    """Co-expression masks are built on each fit's own train fold (the outer
    train for the final fits), so their models drop the proteins no module
    covers, unlike the expert mask; the family is tuned on version 1."""
    data, cohort = _data()
    splits = _splits(cohort)
    arm = _pae_arm(tmp_path, coexp=True)
    masks = ["expert_tau1", "coexp_v01", "coexp_v02"]
    store = _run(tmp_path / "run", arm, data, splits, masks, outer_folds=[0])
    fit = pd.read_parquet(store.artifact_path("pae_cox", "fit"))
    dropped = fit.groupby("mask_id")["n_dropped"].first()
    assert dropped["expert_tau1"] == 0
    assert dropped["coexp_v01"] > 0 and dropped["coexp_v02"] > 0
    table = read_fold_table(store, "pae_cox").set_index("mask_id")
    params = json.loads(table.loc["coexp_v02", "params"])
    assert params["tuning_masks"] == ["coexp_v01"] and params["family"] == "coexp"


def test_vae_arm_runs_and_records(tmp_path: Path) -> None:
    """The VAE arm fits every seed, records dead hidden units and collapsed
    latents, and stores one coefficient per latent dimension."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(
        tmp_path / "vae",
        VaeCoxArm(_vae_cfg(), _SETTINGS),
        data,
        splits,
        ["none"],
        outer_folds=[0],
    )
    fit = pd.read_parquet(store.artifact_path("vae_cox", "fit"))
    assert len(fit) == len(_SEEDS)
    assert fit[["dead_hidden_encoder", "dead_hidden_decoder"]].notna().all().all()
    coef = pd.read_parquet(store.artifact_path("vae_cox", "coef"))
    latent_dim = int(fit["hp_latent_dim"].iloc[0])
    assert (coef.groupby("seed").size() == latent_dim).all()
    assert read_fold_table(store, "vae_cox")["c_harrell"].notna().all()


_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "06_train_representations.py"
)


def _load_script(monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location("train_representations", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _project(root: Path, gate_open: bool) -> tuple[DictConfig, Path, pd.Series]:
    """The 339-patient synthetic project of ``tests/test_coxnet.py`` (80
    proteins) with a mask folder, tiny models and one outer fold."""
    cfg, base_yaml, rids = _synthetic_project(root, gate_open)
    masks_dir = root / "data" / "processed" / "masks"
    _write_masks(masks_dir, 80, 20, n_perm=3)
    coexp_dir = root / "data" / "interim" / "coexp"
    coexp_dir.mkdir(parents=True)
    cfg.model = OmegaConf.create({**_pae_cfg(), "n_trials": 2})
    cfg.vae_model = OmegaConf.create({**_vae_cfg(), "n_trials": 2})
    cfg.representation = OmegaConf.create(
        {
            "arm": "pae_cox",
            "reps": [1],
            "outer_folds": [0],
            "store_mode": "merge",
            "resume": False,
            "seeds": [0, 1],
            "tuning_seed": 0,
            "device": "cpu",
            "near_zero_variance": 0.01,
            "n_startup_trials": 2,
            "optuna_dir": str(root / "outputs" / "optuna"),
            "alphas": list(_ALPHAS),
            "reconstruction_ratio": 1.2,
            "masks": {
                "masks_dir": str(masks_dir),
                "expert": "expert_tau1",
                "n_permutations": 3,
                "permuted_tuning": ["perm_s0001", "perm_s0002"],
                "coexp_versions": 1,
                "coexp_tuning_version": 1,
                "coexp_dir": str(coexp_dir),
                "coexp_on_miss": "build",
            },
            "outputs": {
                "arm_log": str(root / "reports" / "logs" / "representations_{arm}.txt")
            },
        }
    )
    return cfg, base_yaml, rids


def test_train_representations_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script refuses to run before G0 (writing nothing, no study), then
    runs both arms: every mask family of pae_cox, the Optuna studies on
    disk, the tuning-mask, weight and reconstruction checks in the logs, and
    no RID anywhere."""
    script = _load_script(monkeypatch)
    closed, closed_base, _ = _project(tmp_path / "closed", False)
    with pytest.raises(G0NotPassedError):
        script.run_representation_arm(closed, base_yaml=closed_base)
    for path in ("data/processed/predictions", "reports", "outputs"):
        assert not (tmp_path / "closed" / path).exists(), path

    cfg, base_yaml, rids = _project(tmp_path / "open", True)
    script.run_representation_arm(cfg, base_yaml=base_yaml)
    cfg.representation.arm = "vae_cox"
    script.run_representation_arm(cfg, base_yaml=base_yaml)
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    table = read_fold_table(store, "pae_cox")
    assert sorted(table["mask_id"]) == sorted(
        ["expert_tau1", "perm_s0001", "perm_s0002", "perm_s0003", "coexp_v01"]
    )
    assert table["c_harrell"].notna().all()
    studies = sorted(
        p.name for p in (tmp_path / "open" / "outputs" / "optuna").iterdir()
    )
    assert studies == [
        "pae_cox_rep1_outer0_coexp.db",
        "pae_cox_rep1_outer0_expert.db",
        "pae_cox_rep1_outer0_perm.db",
        "vae_cox_rep1_outer0.db",
    ]
    logs = tmp_path / "open" / "reports" / "logs"
    pae_log = (logs / "representations_pae_cox.txt").read_text(encoding="utf-8")
    vae_log = (logs / "representations_vae_cox.txt").read_text(encoding="utf-8")
    assert "Mask check: largest |weight| outside the mask over these fits 0 " in pae_log
    assert "Permuted tuning masks against the other permuted masks" in pae_log
    assert "needs both stores" in pae_log  # the VAE ran after it
    assert "Reconstruction check (repetition 1" in vae_log and "ratio" in vae_log
    assert "mask perm_s0001 " not in pae_log  # runner lines: the expert mask only
    tokens_rids = {str(int(r)) for r in rids}
    for path in (
        logs / "representations_pae_cox.txt",
        logs / "representations_vae_cox.txt",
        store.fold_table_path("pae_cox"),
        store.fold_table_path("vae_cox"),
    ):
        text = path.read_text(encoding="utf-8")
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not tokens_rids & tokens, f"{path.name} contains patient identifiers"


#: The ``nopc1`` variant of ``configs/train_representations.yaml`` (Δ_bio⊥),
#: with the same keys; the synthetic project keeps its 3 permuted masks.
_NOPC1 = {
    "description": "test: train-fold PC1 removed, repetition 1",
    "arms": ["pae_cox"],
    "remove_pc1": True,
    "overrides": {
        "representation": {
            "reps": [1],
            "masks": {"n_permutations": 3, "coexp_versions": 0},
        },
        "nested_cv": {"store_inner_predictions": False},
    },
}


def _tree_sha256(folder: Path) -> dict[str, str]:
    """sha256 of every file directly in ``folder`` (not in subfolders)."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


def test_train_representations_script_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``representation.variant=nopc1`` (Δ_bio⊥): refused before
    G0 (nothing written, no study); then a store ``pae_cox__nopc1`` with
    ``remove_pc1: true`` in its identity, repetition 1 only although the
    config lists two, the expert and permuted masks without co-expression, no
    inner predictions, its Optuna studies in a folder of their own, its own
    log, PC1-removed matrices in the fold cache; the main analysis's store,
    log and studies byte-identical. The VAE has no such variant."""
    script = _load_script(monkeypatch)
    closed, closed_base, _ = _project(tmp_path / "closed", False)
    closed.representation.variants = {"nopc1": _NOPC1}
    closed.representation.variant = "nopc1"
    with pytest.raises(G0NotPassedError):
        script.run_representation_arm(closed, base_yaml=closed_base)
    for path in ("data/processed/predictions", "data/interim/folds", "reports"):
        assert not (tmp_path / "closed" / path).exists(), path
    assert not (tmp_path / "closed" / "outputs").exists()

    root = tmp_path / "open"
    cfg, base_yaml, rids = _project(root, True)
    cfg.representation.variants = {"nopc1": _NOPC1}
    cfg.representation.variant = None
    script.run_representation_arm(cfg, base_yaml=base_yaml)  # the main analysis
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    log_of = str(cfg.representation.outputs.arm_log)
    optuna_dir = root / "outputs" / "optuna"
    main_files = [
        store.predictions_path("pae_cox"),
        store.inner_path("pae_cox"),
        store.fold_table_path("pae_cox"),
        store.meta_path("pae_cox"),
        store.artifact_path("pae_cox", "fit"),
        store.artifact_path("pae_cox", "coef"),
        Path(log_of.format(arm="pae_cox")),
    ]
    before = _sha256s(main_files)
    studies = _tree_sha256(optuna_dir)
    assert sorted(studies) == [
        "pae_cox_rep1_outer0_coexp.db",
        "pae_cox_rep1_outer0_expert.db",
        "pae_cox_rep1_outer0_perm.db",
    ]

    cfg.representation.reps = [1, 2]  # the variant runs repetition 1 only
    cfg.representation.variant = "nopc1"
    script.run_representation_arm(cfg, base_yaml=base_yaml)
    name = "pae_cox__nopc1"
    assert _sha256s(main_files) == before
    assert _tree_sha256(optuna_dir) == studies
    assert sorted(p.name for p in optuna_dir.iterdir() if p.is_dir()) == [name]
    assert sorted(p.name for p in (optuna_dir / name).iterdir()) == [
        "pae_cox_rep1_outer0_expert.db",
        "pae_cox_rep1_outer0_perm.db",
    ]

    main_meta = json.loads(store.meta_path("pae_cox").read_text(encoding="utf-8"))
    meta = json.loads(store.meta_path(name).read_text(encoding="utf-8"))
    assert main_meta["identity"]["remove_pc1"] is False
    assert meta["store_name"] == name and meta["identity"]["remove_pc1"] is True
    for key in ("data_fingerprint", "seeds", "base_seed", "runner_version"):
        assert meta["identity"][key] == main_meta["identity"][key], key
    assert not store.inner_path(name).exists() and "inner" not in meta["files"]
    table = read_fold_table(store, name)
    assert set(table["rep"]) == {1} and set(table["outer_fold"]) == {0}
    assert sorted(table["mask_id"]) == sorted(
        ["expert_tau1", "perm_s0001", "perm_s0002", "perm_s0003"]
    )
    assert table["c_harrell"].notna().all()
    predictions = read_predictions(store, name)
    assert set(predictions["rep"]) == {1}
    assert sorted(predictions["seed"].unique()) == [-1, 0, 1]

    cache = Path(cfg.data.outputs.fold_cache_dir)
    nopc1 = sorted(cache.rglob("zscore_nopc1_meta.json"))
    assert len(nopc1) == 1 + 3  # outer fold 0 and its 3 inner folds
    assert all(p.relative_to(cache).parts[:2] == ("rep1", "outer0") for p in nopc1)
    for path in nopc1:
        fold_meta = json.loads(path.read_text(encoding="utf-8"))
        assert fold_meta["remove_pc1"] is True and fold_meta["audit"]["pc1_removed"]

    log_path = Path(log_of.format(arm=name))
    log = log_path.read_text(encoding="utf-8")
    assert "variant 'nopc1' (store 'pae_cox__nopc1')" in log
    assert "remove_pc1     : True" in log and "G0 passed" in log
    assert "Reconstruction check: main analysis only" in log
    tokens_rids = {str(int(r)) for r in rids}
    for path in (log_path, store.fold_table_path(name)):
        text = path.read_text(encoding="utf-8")
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not tokens_rids & tokens, f"{path.name} contains patient identifiers"

    cfg.representation.arm = "vae_cox"
    with pytest.raises(ValueError, match="defined for"):
        script.run_representation_arm(cfg, base_yaml=base_yaml)
    assert not store.meta_path("vae_cox").exists()


def test_fit_needs_a_model_seed(tmp_path: Path) -> None:
    """A neural arm cannot run without seeds (the runner's ``seed = -1``)."""
    data, cohort = _data()
    splits = _splits(cohort)
    with pytest.raises(ValueError, match="needs model seeds"):
        run_nested_cv(
            _pae_arm(tmp_path),
            splits,
            [1],
            data=data,
            store=_store(tmp_path / "noseed"),
            options=_options(),
            mask_ids=["expert_tau1"],
            outer_folds=[0],
        )
