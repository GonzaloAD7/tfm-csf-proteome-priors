"""Tests for the base Hydra configuration."""

from __future__ import annotations

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from tfm.utils.io import project_root


def _compose_base() -> OmegaConf:
    """Compose the ``base`` config from the repository ``configs/`` directory.

    ``@hydra.main`` primes the ``HydraConfig`` singleton automatically, but
    ``initialize_config_dir`` + ``compose`` does not — so we prime it manually
    to make ``${hydra:runtime.cwd}`` resolvable.
    """
    config_dir = project_root() / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="base", return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    return cfg


def test_base_config_composes_and_has_minimum_keys() -> None:
    """base.yaml must expose seed, device, paths, logging and the default model."""
    cfg = _compose_base()

    assert isinstance(cfg.seed, int)
    assert isinstance(cfg.device, str) and cfg.device

    for key in (
        "data",
        "interim",
        "processed",
        "reports",
        "logs",
        "external",
        "adni_data_dir",
    ):
        assert key in cfg.paths, f"missing paths.{key}"

    assert "level" in cfg.logging
    assert "dir" in cfg.logging

    assert cfg.model.name == "pathway_ae"
    assert "search_space" in cfg.model

    # Every interpolation our configs own (${hydra:runtime.cwd},
    # ${oc.env:...}, ${paths.*}) must resolve without error. We check the
    # user-facing sub-trees; Hydra's own internal sweep/job block is not ours
    # to validate here.
    for section in (cfg.paths, cfg.logging, cfg.model):
        OmegaConf.to_container(section, resolve=True, throw_on_missing=True)


def test_preregistration_gate_key() -> None:
    """base.yaml carries the G0 gate (ADR-0017, ADR-0028).

    `g0_passed` is a bool. The test does not pin its value, because the author
    flips it after registering the preregistration.
    """
    cfg = _compose_base()

    assert "preregistration" in cfg
    assert isinstance(cfg.preregistration.g0_passed, bool)


def test_env_override_propagates_to_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing an env var must flow through `.env -> config -> code`."""
    monkeypatch.setenv("ADNI_DATA_DIR", "/tmp/adni-override")

    cfg = _compose_base()

    assert cfg.paths.adni_data_dir == "/tmp/adni-override"
