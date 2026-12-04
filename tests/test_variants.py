"""Tests of the named sensitivity variants of an arm (``tfm.training.variants``).

Synthetic configs, the project's two arm configs (composed with Hydra) and a
small synthetic cohort through the runner with the clinical ridge arm of
``tests/test_nested_cv.py``. Nothing reads ADNI data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from tests.test_nested_cv import (
    SurvivalRidgeArm,
    _cohort,
    _compose,
    _options,
    _splits,
    _store,
)
from tfm.training.nested_cv import (
    ARTIFACT_SEPARATOR,
    PredictionStore,
    read_predictions,
    run_nested_cv,
)
from tfm.training.variants import (
    STORE_SEPARATOR,
    ArmVariant,
    apply_variant,
    override_keys,
    read_variant,
    store_name,
    variant_lines,
)


def _block(variant: Any = "nopc1", **spec: Any) -> DictConfig:
    """A script block with one variant ``nopc1`` (fields overridable)."""
    nopc1: dict[str, Any] = {
        "description": "test variant",
        "arms": ["pc1_cox"],
        "remove_pc1": True,
        "overrides": {"baseline": {"reps": [1]}, "nested_cv": {"store_inner": False}},
    }
    nopc1.update(spec)
    return OmegaConf.create(
        {"model": "pc1_cox", "variant": variant, "variants": {"nopc1": nopc1}}
    )


def _cfg() -> DictConfig:
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "baseline": {"reps": [1, 2, 3, 4, 5], "store_mode": "merge"},
            "nested_cv": {"store_inner": True, "n_jobs": 4},
        }
    )
    OmegaConf.set_struct(cfg, True)  # as Hydra hands it to a script
    return cfg


# -----------------------------------------------------------------------------
# Reading and checking a variant.
# -----------------------------------------------------------------------------


def test_read_variant_and_store_names() -> None:
    """``variant: null`` is the main analysis; a declared variant is read with
    its fields, and its store is ``<arm>__<variant>``."""
    assert read_variant(_block(None), "pc1_cox") is None
    assert read_variant(OmegaConf.create({"model": "x"}), "pc1_cox") is None
    variant = read_variant(_block(), "pc1_cox")
    assert isinstance(variant, ArmVariant)
    assert variant.name == "nopc1" and variant.arms == ("pc1_cox",)
    assert variant.remove_pc1 is True and variant.description == "test variant"
    assert variant.store_name("pc1_cox") == "pc1_cox__nopc1"
    assert store_name("pc1_cox", variant) == "pc1_cox__nopc1"
    assert store_name("pc1_cox", None) == "pc1_cox"
    assert override_keys(variant) == ["baseline.reps", "nested_cv.store_inner"]
    # The separator is the runner's: no artifact key may contain it.
    assert STORE_SEPARATOR == ARTIFACT_SEPARATOR == "__"
    with pytest.raises(ValueError, match="defined for"):
        variant.store_name("pae_cox")
    plain = read_variant(_block(remove_pc1=False, overrides=None), "pc1_cox")
    assert plain is not None and plain.remove_pc1 is False and not plain.overrides


@pytest.mark.parametrize(
    ("block", "match"),
    [
        (_block("other"), "Unknown variant"),
        (OmegaConf.create({"variant": "nopc1"}), "Unknown variant"),
        (_block(arms=["pae_cox"]), "defined for"),
        (_block(arms=[]), "names no arm"),
        (_block(arms="pc1_cox"), "list of arm names"),
        (_block(arms=["pc1_cox", "pc1_cox"]), "repeat"),
        (_block(remove_pc1="false"), "true or false"),
        (_block(overrides=[1]), "mapping"),
        (_block(extra=1), "unknown keys"),
        (_block(overrides={"baseline": {"variant": "x"}}), "selection"),
        (_block(overrides={"baseline": {"variants": {"a": 1}}}), "selection"),
    ],
)
def test_read_variant_refusals(block: DictConfig, match: str) -> None:
    """Undeclared variants, a variant of another arm and malformed blocks are
    refused before anything runs."""
    with pytest.raises(ValueError, match=match):
        read_variant(block, "pc1_cox")


def test_variant_names_are_file_safe() -> None:
    """A variant name ends up in file names: lowercase letters and digits."""
    for bad in ("NoPC1", "no_pc1", "no-pc1", ""):
        with pytest.raises(ValueError):
            ArmVariant(name=bad, arms=("pc1_cox",))


# -----------------------------------------------------------------------------
# Applying it.
# -----------------------------------------------------------------------------


def test_apply_variant_overrides() -> None:
    """The overrides replace existing keys (lists replaced, not appended) in a
    copy; the main analysis gets its config back unchanged; a key that does
    not exist is refused, so a typo cannot pass silently."""
    cfg = _cfg()
    assert apply_variant(cfg, None) is cfg
    variant = read_variant(_block(), "pc1_cox")
    merged = apply_variant(cfg, variant)
    assert list(merged.baseline.reps) == [1]
    assert merged.nested_cv.store_inner is False
    assert merged.nested_cv.n_jobs == 4 and merged.baseline.store_mode == "merge"
    assert list(cfg.baseline.reps) == [1, 2, 3, 4, 5]  # the input is untouched
    assert cfg.nested_cv.store_inner is True
    typo = read_variant(
        _block(overrides={"baseline": {"rep": [1]}, "nested_cv": {"n_job": 1}}),
        "pc1_cox",
    )
    with pytest.raises(ValueError, match=r"baseline\.rep.*nested_cv\.n_job"):
        apply_variant(cfg, typo)


def test_variant_lines_record_the_variant() -> None:
    """The arm log records the store, the PC1 removal and every override."""
    assert variant_lines(None, "pc1_cox") == [
        "Variant          : none (main analysis; store 'pc1_cox')"
    ]
    lines = variant_lines(read_variant(_block(), "pc1_cox"), "pc1_cox")
    text = "\n".join(lines)
    assert "'pc1_cox__nopc1'" in text and "test variant" in text
    assert "remove_pc1     : True" in text
    assert "override       : baseline.reps = [1]" in text
    assert "override       : nested_cv.store_inner = false" in text


# -----------------------------------------------------------------------------
# The project's configs.
# -----------------------------------------------------------------------------


def test_project_configs_declare_nopc1() -> None:
    """``nopc1`` (Δ_bio⊥, a preregistered sensitivity) is declared for
    ``pc1_cox`` and ``pae_cox`` only: repetition 1, the PC1-removed proteome,
    no inner predictions; ``pc1_cox`` keeps its 999 permutations of
    repetition 1, ``pae_cox`` its 30 and no co-expression mask. The main
    analysis is the default."""
    baselines = _compose("train_baselines")
    assert baselines.baseline.variant is None
    assert read_variant(baselines.baseline, "pc1_cox") is None
    baselines.baseline.variant = "nopc1"
    pc1 = read_variant(baselines.baseline, "pc1_cox")
    assert pc1 is not None and pc1.remove_pc1 and pc1.arms == ("pc1_cox",)
    merged = apply_variant(baselines, pc1)
    assert list(merged.baseline.reps) == [1]
    assert merged.nested_cv.store_inner_predictions is False
    assert int(merged.baseline.pc1_cox.n_permutations_rep1) == 999
    assert merged.baseline.pc1_cox.expert == "expert_tau1"
    for other in ("coxnet", "pca_cox", "clinical_full"):
        with pytest.raises(ValueError, match="defined for"):
            read_variant(baselines.baseline, other)

    representations = _compose("train_representations")
    assert representations.representation.variant is None
    representations.representation.variant = "nopc1"
    pae = read_variant(representations.representation, "pae_cox")
    assert pae is not None and pae.remove_pc1 and pae.arms == ("pae_cox",)
    merged = apply_variant(representations, pae)
    block = merged.representation
    assert list(block.reps) == [1]
    assert int(block.masks.n_permutations) == 30
    assert int(block.masks.coexp_versions) == 0
    assert list(block.masks.permuted_tuning) == [
        "perm_s0001",
        "perm_s0002",
        "perm_s0003",
    ]
    assert list(block.seeds) == [0, 1, 2, 3, 4]
    assert merged.nested_cv.store_inner_predictions is False
    assert int(merged.model.n_trials) == 20  # the main analysis's budget
    with pytest.raises(ValueError, match="defined for"):
        read_variant(representations.representation, "vae_cox")


# -----------------------------------------------------------------------------
# A store and its variant's store never touch each other's files.
# -----------------------------------------------------------------------------


def _hashes(store: PredictionStore, name: str) -> dict[str, str]:
    """sha256 of every file of a store, by role (artifacts by exact name)."""
    files = {
        "predictions": store.predictions_path(name),
        "inner": store.inner_path(name),
        "fold_table": store.fold_table_path(name),
        "meta": store.meta_path(name),
        "coef": store.artifact_path(name, "coef"),
    }
    return {
        role: hashlib.sha256(path.read_bytes()).hexdigest()
        for role, path in files.items()
        if path.exists()
    }


class _BadKeyArm(SurvivalRidgeArm):
    """An arm whose artifact key contains the store separator."""

    def artifacts(self, model: Any, train: Any) -> dict[str, pd.DataFrame]:
        return {"nopc1__coef": super().artifacts(model, train)["coef"]}


def test_main_and_variant_stores_never_touch(tmp_path: Path) -> None:
    """``<arm>__<variant>`` is a store of its own: rewriting the arm's store
    (merge or replace) leaves the variant's files byte-identical, and the
    other way round; the arm's metadata never lists the variant's artifacts;
    an artifact key with the separator is refused."""
    data, _, cohort = _cohort()
    splits = _splits(cohort)
    store = _store(tmp_path)
    kwargs: dict[str, Any] = {"data": data, "store": store, "options": _options()}
    arm, name, alt = SurvivalRidgeArm(), "ridge_surv", "ridge_surv__alt"
    run_nested_cv(arm, splits, [1], **kwargs)
    run_nested_cv(arm, splits, [1], store_name=alt, **kwargs)
    variant = _hashes(store, alt)
    assert sorted(variant) == ["coef", "fold_table", "inner", "meta", "predictions"]

    for mode in ("merge", "replace"):
        run_nested_cv(arm, splits, [1], mode=mode, **kwargs)
        assert _hashes(store, alt) == variant, mode
        meta = json.loads(store.meta_path(name).read_text(encoding="utf-8"))
        assert sorted(meta["files"]) == [
            "artifact:coef",
            "fold_table",
            "inner",
            "predictions",
        ]
    main = _hashes(store, name)
    run_nested_cv(arm, splits, [1], store_name=alt, mode="replace", **kwargs)
    assert _hashes(store, name) == main
    for role in ("predictions", "inner", "fold_table", "coef"):
        assert _hashes(store, alt)[role] == variant[role], role  # deterministic
    pd.testing.assert_frame_equal(
        read_predictions(store, name), read_predictions(store, alt)
    )
    with pytest.raises(ValueError, match="separates"):
        run_nested_cv(
            _BadKeyArm(), splits, [1], store_name="bad", outer_folds=[0], **kwargs
        )
