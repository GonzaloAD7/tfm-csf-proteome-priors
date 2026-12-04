"""Named sensitivity variants of an arm, each into its own store.

A variant reruns an arm of the main analysis with a preregistered change and
writes a store of its own, ``<arm>__<variant>``: the runner never merges a
store across ``remove_pc1`` or any other identity field, and a
variant must never overwrite the main analysis's store, log or Optuna
studies. Each variant is declared in the arm script's config, so that a run
is described by versioned files and not by a command line:

.. code-block:: yaml

    baseline:
      variant: null              # the main analysis
      variants:
        nopc1:                   # Δ_bio⊥ (preregistered sensitivity, ADR-0025)
          arms: [pc1_cox]        # the arms it is defined for
          remove_pc1: true       # the fold pipeline removes the train PC1
          overrides:             # merged into the config (lists replaced)
            baseline:
              reps: [1]
            nested_cv:
              store_inner_predictions: false

:func:`read_variant` reads and checks the block; :func:`apply_variant` returns
a copy of the config with the overrides merged (every overridden key must
already exist, so a typo cannot pass silently); :func:`variant_lines` gives
the log lines that record it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

#: Separator between an arm's name and its variant in a store name; the same
#: as the runner's ``ARTIFACT_SEPARATOR``, which no artifact key may contain,
#: so a store ``<arm>`` never claims the artifact files of ``<arm>__<variant>``.
STORE_SEPARATOR: str = "__"
#: A variant name: lowercase letters and digits (it ends up in file names).
_VARIANT_RE = re.compile(r"^[a-z0-9]+$")
#: Keys a variant block may hold.
_VARIANT_KEYS: frozenset[str] = frozenset(
    {"arms", "remove_pc1", "overrides", "description"}
)
_MISSING = object()


@dataclass(frozen=True)
class ArmVariant:
    """One sensitivity variant of an arm.

    Attributes:
        name: The variant (``nopc1``); the store is ``<arm>__<name>``.
        arms: Arms the variant is defined for.
        remove_pc1: Run on the proteome with the train-fold PC1 removed
            (``RunnerOptions.remove_pc1``; inner folds refit it).
        overrides: Nested mapping merged into the config (plain values, with
            interpolations already resolved).
        description: One line for the log.
    """

    name: str
    arms: tuple[str, ...]
    remove_pc1: bool = False
    overrides: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""

    def __post_init__(self) -> None:
        if not _VARIANT_RE.match(self.name):
            raise ValueError(
                "A variant name is made of lowercase letters and digits: "
                f"{self.name!r}."
            )
        if not self.arms:
            raise ValueError(f"Variant {self.name!r} names no arm.")

    def store_name(self, arm: str) -> str:
        """``<arm>__<variant>``."""
        if arm not in self.arms:
            raise ValueError(
                f"Variant {self.name!r} is defined for {list(self.arms)}, not {arm!r}."
            )
        return f"{arm}{STORE_SEPARATOR}{self.name}"


def store_name(arm: str, variant: ArmVariant | None) -> str:
    """The store of ``arm`` in the main analysis (``None``) or a variant."""
    return arm if variant is None else variant.store_name(arm)


def read_variant(block: DictConfig, arm: str) -> ArmVariant | None:
    """The variant selected in ``block.variant``, or ``None`` for the main run.

    Args:
        block: The script's block (``cfg.baseline``, ``cfg.representation``)
            with ``variant`` and ``variants``.
        arm: The arm about to run.

    Returns:
        The variant, checked, with its overrides resolved.

    Raises:
        ValueError: If the variant is not defined, is not defined for ``arm``,
            or its block has unknown keys or malformed overrides.
    """
    selected = block.get("variant")
    if selected is None:
        return None
    name = str(selected)
    variants = block.get("variants")
    if variants is None or name not in variants:
        defined = [] if variants is None else sorted(str(k) for k in variants)
        raise ValueError(f"Unknown variant {name!r}; defined: {defined}.")
    spec = OmegaConf.to_container(variants[name], resolve=True)
    if not isinstance(spec, dict):
        raise ValueError(f"Variant {name!r} must be a mapping.")
    unknown = sorted(str(k) for k in spec if str(k) not in _VARIANT_KEYS)
    if unknown:
        raise ValueError(f"Variant {name!r} has unknown keys {unknown}.")
    arms = spec.get("arms") or []
    if not isinstance(arms, list) or not all(isinstance(a, str) and a for a in arms):
        raise ValueError(f"Variant {name!r}: arms must be a list of arm names.")
    if len(set(arms)) != len(arms):
        raise ValueError(f"Variant {name!r}: arms repeat a name.")
    remove_pc1 = spec.get("remove_pc1", False)
    if not isinstance(remove_pc1, bool):
        raise ValueError(f"Variant {name!r}: remove_pc1 must be true or false.")
    overrides = spec.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Variant {name!r}: overrides must be a mapping.")
    variant = ArmVariant(
        name=name,
        arms=tuple(arms),
        remove_pc1=remove_pc1,
        overrides=cast(dict[str, Any], overrides),
        description=str(spec.get("description") or ""),
    )
    selecting = [
        key
        for key in override_keys(variant)
        if key.split(".")[-1] == "variant" or "variants" in key.split(".")
    ]
    if selecting:
        raise ValueError(
            f"Variant {name!r} overrides the variant selection itself: {selecting}."
        )
    variant.store_name(arm)  # raises if the variant is not defined for the arm
    return variant


def _leaf_keys(tree: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Dotted keys of the leaves of a nested mapping (lists are leaves)."""
    keys: list[str] = []
    for key, value in tree.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            keys += _leaf_keys(value, f"{dotted}.")
        else:
            keys.append(dotted)
    return keys


def override_keys(variant: ArmVariant) -> list[str]:
    """The dotted config keys a variant replaces."""
    return _leaf_keys(variant.overrides)


def apply_variant(cfg: DictConfig, variant: ArmVariant | None) -> DictConfig:
    """A copy of ``cfg`` with the variant's overrides merged in.

    Lists are replaced, not appended (OmegaConf's merge). Every overridden key
    must exist in ``cfg``: a variant replaces settings of the main analysis,
    it never adds new ones.

    Raises:
        ValueError: If an overridden key does not exist in ``cfg``.
    """
    if variant is None:
        return cfg
    missing = [
        key
        for key in override_keys(variant)
        if OmegaConf.select(cfg, key, default=_MISSING) is _MISSING
    ]
    if missing:
        raise ValueError(
            f"Variant {variant.name!r} overrides keys that the config lacks: "
            f"{missing}."
        )
    merged = OmegaConf.merge(cfg, OmegaConf.create(dict(variant.overrides)))
    return cast(DictConfig, merged)


def variant_lines(variant: ArmVariant | None, arm: str) -> list[str]:
    """Header lines of an arm log that record the variant (aggregates only)."""
    if variant is None:
        return [f"Variant          : none (main analysis; store {arm!r})"]
    lines = [
        f"Variant          : {variant.name!r} -> store {variant.store_name(arm)!r}"
        + (f" ({variant.description})" if variant.description else ""),
        (
            f"  remove_pc1     : {variant.remove_pc1} (train-fold PC1 removed from the "
            "proteome; every inner fold refits it)"
            if variant.remove_pc1
            else "  remove_pc1     : False"
        ),
    ]
    for key in override_keys(variant):
        value = OmegaConf.select(OmegaConf.create(dict(variant.overrides)), key)
        plain = (
            OmegaConf.to_container(value, resolve=True)
            if OmegaConf.is_config(value)
            else value
        )
        lines.append(f"  override       : {key} = {json.dumps(plain)}")
    return lines
