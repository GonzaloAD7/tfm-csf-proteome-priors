"""Subject-level nested cross-validation splits.

Implements the project's anti-leakage gatekeeper: produces nested CV indices
at the subject (``RID``) level only, with stratification by the 4-cell
``event × APOE4_carrier`` scheme defined in **ADR-0006** (supersedes an
earlier 6-cell ``event × APOE4 ∈ {0,1,2}`` scheme to avoid degenerate
APOE4=2 cells under 5-fold splitting). The canonical cohort size is
**N = 339** per **ADR-0009** (supersedes ADR-0007's N=338 after one subject was
found to sit exactly on the 730-day filter B boundary).

The function emits only RID lists — never values, never fitted statistics —
so it is structurally incapable of leaking train information into test. Any
transformation that does use data statistics (ComBat, scalers, imputation)
runs downstream inside the outer training fold, never here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold

from tfm.utils.io import project_root
from tfm.utils.logging import get_logger

logger = get_logger(__name__)


# ADR-0009: canonical cohort size locked at 339 (170 events, 169 censored).
EXPECTED_COHORT_N: int = 339

# Only the ADR-0006 binary scheme is in scope. The dose-response
# scheme (APOE4 ∈ {0,1,2}) is explicitly a post-hoc subgroup analysis
# (secondary), not a stratification axis.
SUPPORTED_STRAT: str = "event_x_apoe4_carrier"


def _load_seed_from_base_config() -> int:
    """Read ``seed`` from ``configs/base.yaml`` without forcing full resolution.

    Avoids resolving the whole config tree (some keys interpolate
    ``${hydra:runtime.cwd}``, which is only defined inside a Hydra run).
    Accesses ``cfg.seed`` directly, which is a literal value.
    """
    base_path = project_root() / "configs" / "base.yaml"
    cfg = OmegaConf.load(base_path)
    return int(cfg.seed)


def _strat_key(df: pd.DataFrame) -> np.ndarray:
    """Encode ``(event, APOE4_carrier)`` as ``2*event + APOE4_carrier``.

    Produces integers in ``{0, 1, 2, 3}`` covering the four ADR-0006 strata:
    0 = (event=0, non-carrier), 1 = (event=0, carrier),
    2 = (event=1, non-carrier), 3 = (event=1, carrier).
    """
    event = df["event"].to_numpy()
    apoe4 = df["APOE4_carrier"].to_numpy()

    if pd.isna(event).any():
        raise ValueError("`event` column contains NaN; cannot stratify.")
    if pd.isna(apoe4).any():
        raise ValueError("`APOE4_carrier` column contains NaN; cannot stratify.")

    event_int = event.astype(int)
    apoe4_int = apoe4.astype(int)

    event_vals = set(np.unique(event_int).tolist())
    apoe4_vals = set(np.unique(apoe4_int).tolist())
    if not event_vals.issubset({0, 1}):
        raise ValueError(f"`event` must be in {{0, 1}}, found {sorted(event_vals)}.")
    if not apoe4_vals.issubset({0, 1}):
        raise ValueError(
            f"`APOE4_carrier` must be in {{0, 1}}, found {sorted(apoe4_vals)}. "
            "ADR-0006 dichotomizes APOE4 alleles to {0} vs {>=1}; pass the "
            "binary carrier indicator, not the raw allele count."
        )

    return 2 * event_int + apoe4_int


def make_nested_cv_splits(
    df: pd.DataFrame,
    n_outer: int = 5,
    n_inner: int = 3,
    seed: int | None = None,
    strat: str = "event_x_apoe4_carrier",
) -> list[dict]:
    """Build subject-level nested cross-validation splits.

    Stratifies by ``event × APOE4_carrier`` (4 cells, ADR-0006) and emits one
    dict per outer fold. The outer ``val_rids`` field is intentionally left
    empty: hyperparameter tuning uses the inner 3-fold per ADR-0006 + the
    project's nested-CV convention, so carving off a stable outer validation
    set would waste data and is not required for any downstream stage.

    The function emits only RID lists. No values, no fitted statistics, no
    scaling. Anti-leakage is structural, not nominal.

    Args:
        df: Cohort dataframe **indexed by ``RID``** with columns ``event``
            (0/1) and ``APOE4_carrier`` (0/1). The row count must equal
            :data:`EXPECTED_COHORT_N` (ADR-0009); the function fails loudly
            otherwise rather than silently re-filtering.
        n_outer: Number of outer folds.
        n_inner: Number of inner folds per outer fold.
        seed: RNG seed. If ``None``, reads ``configs/base.yaml::seed``.
        strat: Stratification key. Only
            :data:`SUPPORTED_STRAT` is supported here; the
            6-cell dose-response scheme is out of scope per ADR-0006.

    Returns:
        A list of length ``n_outer``; each element is a dict with keys
        ``outer_fold`` (int, 0-based), ``train_rids`` (sorted ascending),
        ``val_rids`` (empty by default — see above), ``test_rids`` (sorted
        ascending), and ``inner_folds`` — a list of length ``n_inner`` of
        dicts with keys ``train_rids`` and ``val_rids`` (each sorted
        ascending). All RIDs are Python ``int`` to keep the pickle stable
        across NumPy version bumps.

    Raises:
        NotImplementedError: If ``strat`` is anything other than
            :data:`SUPPORTED_STRAT`.
        ValueError: If ``df`` is not indexed by ``RID``, has a non-unique
            index, lacks the required columns, contains NaN in ``event`` or
            ``APOE4_carrier``, or has a row count different from
            :data:`EXPECTED_COHORT_N`.
    """
    if strat != SUPPORTED_STRAT:
        raise NotImplementedError(
            f"strat={strat!r} is not supported. Only "
            f"strat={SUPPORTED_STRAT!r} is implemented, per ADR-0006; the 6-cell "
            "event × APOE4 ∈ {0,1,2} scheme is a post-hoc subgroup analysis."
        )

    if df.index.name != "RID":
        raise ValueError(
            f"Input df must be indexed by RID; got index name {df.index.name!r}. "
            "Call `df.set_index('RID')` upstream."
        )
    if not df.index.is_unique:
        raise ValueError("RID index must be unique; found duplicates.")

    missing_cols = [c for c in ("event", "APOE4_carrier") if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input df is missing required columns: {missing_cols}. "
            "Provide `event` (0/1) and `APOE4_carrier` (0/1)."
        )

    n = len(df)
    if n != EXPECTED_COHORT_N:
        raise ValueError(
            f"Expected N={EXPECTED_COHORT_N} (ADR-0009), got N={n}. "
            "Do not silently re-filter; investigate cohort drift before "
            "producing splits (the boundary subject of ADR-0009 is the canonical "
            "+1 vs ADR-0007's stated N=338)."
        )

    resolved_seed = _load_seed_from_base_config() if seed is None else int(seed)

    rids = np.asarray(df.index.to_numpy(), dtype=np.int64)
    y_strat = _strat_key(df)

    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=resolved_seed)

    splits: list[dict] = []
    placeholder_x = np.zeros(n, dtype=np.int8)

    for outer_fold, (train_idx, test_idx) in enumerate(
        outer.split(placeholder_x, y_strat)
    ):
        train_rids = sorted(int(r) for r in rids[train_idx])
        test_rids = sorted(int(r) for r in rids[test_idx])

        # Deterministic inner seed offset, distinct per outer fold.
        inner_seed = resolved_seed + outer_fold + 1
        inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=inner_seed)

        inner_rids = rids[train_idx]
        inner_y = y_strat[train_idx]
        inner_placeholder = np.zeros(len(inner_rids), dtype=np.int8)

        inner_folds: list[dict] = []
        for inner_train_idx, inner_val_idx in inner.split(inner_placeholder, inner_y):
            inner_folds.append(
                {
                    "train_rids": sorted(int(r) for r in inner_rids[inner_train_idx]),
                    "val_rids": sorted(int(r) for r in inner_rids[inner_val_idx]),
                }
            )

        splits.append(
            {
                "outer_fold": int(outer_fold),
                "train_rids": train_rids,
                "val_rids": [],  # see docstring
                "test_rids": test_rids,
                "inner_folds": inner_folds,
            }
        )

    logger.info(
        "Built %d outer × %d inner CV splits (N=%d, seed=%d, strat=%s).",
        n_outer,
        n_inner,
        n,
        resolved_seed,
        strat,
    )
    return splits


__all__ = [
    "EXPECTED_COHORT_N",
    "SUPPORTED_STRAT",
    "make_nested_cv_splits",
]


# Re-export path helper used by callers that want to derive the default
# pickle location without re-hardcoding it. Not strictly part of the public
# function signature but useful for the driver script and downstream loaders.
DEFAULT_PICKLE_RELPATH: Path = Path("data") / "processed" / "cv_splits.pkl"
