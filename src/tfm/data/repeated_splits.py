"""Repeated nested cross-validation splits (ADR-0024).

ADR-0024 repeats the single nested CV five times with different
partitions (5 × 5, J = 25 outer evaluations). Repetition ``r`` is
:func:`tfm.data.splits.make_nested_cv_splits` called with the ``r``-th seed of
``configs/base.yaml`` (``splits.repeated.seeds``: 42, 43, 44, 45, 46), so the
``event × APOE4_carrier`` stratification (ADR-0006) and the inner seed rule
(``seed + outer_fold + 1``) are those of the single split, unchanged. Repetition 1
(seed 42, the global seed) is the existing ``data/processed/cv_splits.pkl``;
repetitions 2 to 5 are ``cv_splits_rep{2..5}.pkl``, written by
``scripts/03e_make_repeated_splits.py``.

Every consumer loads the splits with :func:`load_repeated_splits`, which
checks each file against the sha256 pinned in the config and re-validates the
nesting invariants before returning them. Like :mod:`tfm.data.splits`, this
module handles RID lists and stratification labels only: no proteomic values,
no fitted statistics. Error messages give counts, never RIDs.
"""

from __future__ import annotations

import hashlib
import pickle
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import adjusted_rand_score

from tfm.data.splits import EXPECTED_COHORT_N, SUPPORTED_STRAT, make_nested_cv_splits
from tfm.utils.logging import get_logger

logger = get_logger(__name__)

#: One outer fold: ``outer_fold``, ``train_rids``, ``val_rids`` (empty),
#: ``test_rids`` and ``inner_folds`` (dicts with ``train_rids``, ``val_rids``).
Fold = dict[str, Any]
#: Repetition number (1-based) → its outer folds.
RepeatedSplits = dict[int, list[Fold]]

FOLD_KEYS: frozenset[str] = frozenset(
    {"outer_fold", "train_rids", "val_rids", "test_rids", "inner_folds"}
)
INNER_FOLD_KEYS: frozenset[str] = frozenset({"train_rids", "val_rids"})

#: Placeholder of the repetition number in ``data.outputs.cv_splits_rep_pkl``.
REP_PLACEHOLDER = "{rep}"

# The four ADR-0006 strata as (event, APOE4_carrier).
_CELLS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


# -----------------------------------------------------------------------------
# Building.
# -----------------------------------------------------------------------------


def build_strat_frame(cohort_parquet: Path, covariates_parquet: Path) -> pd.DataFrame:
    """Load cohort + covariates and emit the RID-indexed stratification frame.

    Moved unchanged from ``scripts/03b_make_splits.py``, which now
    imports it, so that both scripts share one implementation.

    Args:
        cohort_parquet: ``data/interim/cohort.parquet`` (``RID``, ``event``).
        covariates_parquet: ``data/interim/covariates_baseline.parquet``
            (``RID``, ``apoe4`` allele count).

    Returns:
        A frame indexed by ``RID`` (sorted) with integer columns ``event`` and
        ``APOE4_carrier`` (ADR-0006: 0 alleles vs at least one).

    Raises:
        ValueError: If APOE4 has missing values or the merge does not give
            :data:`~tfm.data.splits.EXPECTED_COHORT_N` subjects (ADR-0009).
    """
    logger.info("Loading cohort from %s", cohort_parquet)
    cohort = pd.read_parquet(cohort_parquet)

    logger.info("Loading covariates from %s", covariates_parquet)
    covariates = pd.read_parquet(covariates_parquet)

    merged = cohort[["RID", "event"]].merge(
        covariates[["RID", "apoe4"]],
        on="RID",
        how="inner",
        validate="1:1",
    )

    if merged["apoe4"].isna().any():
        n_na = int(merged["apoe4"].isna().sum())
        raise ValueError(
            f"APOE4 has {n_na} NaN values; cannot derive APOE4_carrier "
            "without imputation, which is explicitly out of scope here."
        )

    merged["APOE4_carrier"] = (merged["apoe4"].astype(int) >= 1).astype(int)
    merged["event"] = merged["event"].astype(int)

    out = merged[["RID", "event", "APOE4_carrier"]].set_index("RID").sort_index()

    if len(out) != EXPECTED_COHORT_N:
        raise ValueError(
            f"Merged cohort yielded N={len(out)}, expected {EXPECTED_COHORT_N} "
            "(ADR-0009). Stop and surface this before producing splits."
        )

    return out


def make_repeated_splits(
    frame: pd.DataFrame,
    seeds: Sequence[int],
    *,
    n_outer: int = 5,
    n_inner: int = 3,
    strat: str = SUPPORTED_STRAT,
) -> RepeatedSplits:
    """Build one nested CV (:mod:`tfm.data.splits`) per seed (ADR-0024).

    Args:
        frame: RID-indexed frame with ``event`` and ``APOE4_carrier``, as
            returned by :func:`build_strat_frame`. One row per subject:
            :func:`~tfm.data.splits.make_nested_cv_splits` rejects a frame
            with repeated RIDs.
        seeds: One seed per repetition, in order; repetition ``r`` uses
            ``seeds[r - 1]``.
        n_outer: Outer folds per repetition.
        n_inner: Inner folds per outer fold.
        strat: Stratification key (only ADR-0006's is supported).

    Returns:
        Repetition number (1-based) → the outer folds of that repetition, each
        exactly as :func:`~tfm.data.splits.make_nested_cv_splits` returns them.

    Raises:
        ValueError: If ``seeds`` is empty or repeats a seed (two repetitions
            would be identical), or if the frame is rejected downstream.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("At least one seed is needed.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(
            f"Seeds {seed_list} repeat a value: two repetitions would be "
            "identical partitions (ADR-0024 asks for different ones)."
        )
    return {
        rep: make_nested_cv_splits(
            frame, n_outer=n_outer, n_inner=n_inner, seed=seed, strat=strat
        )
        for rep, seed in enumerate(seed_list, start=1)
    }


def serialize_splits(splits: Sequence[Fold]) -> bytes:
    """Bytes that :func:`tfm.utils.io.save_pickle` writes for ``splits``."""
    return pickle.dumps(splits, protocol=pickle.HIGHEST_PROTOCOL)


def splits_sha256(splits: Sequence[Fold]) -> str:
    """sha256 of the file that :func:`tfm.utils.io.save_pickle` would write."""
    return hashlib.sha256(serialize_splits(splits)).hexdigest()


# -----------------------------------------------------------------------------
# Validation.
# -----------------------------------------------------------------------------


def _rid_set(values: Any, label: str) -> set[int]:
    """Check one RID list (Python ints, sorted, no repeats) and return its set."""
    if not isinstance(values, list):
        raise ValueError(f"{label} must be a list, got {type(values).__name__}.")
    if any(not isinstance(r, int) or isinstance(r, bool) for r in values):
        raise ValueError(
            f"{label}: RIDs must be Python int (split-file contract, which keeps "
            "the pickle stable across NumPy versions)."
        )
    if values != sorted(values):
        raise ValueError(f"{label}: RIDs must be sorted ascending.")
    out = set(values)
    if len(out) != len(values):
        raise ValueError(f"{label}: {len(values) - len(out)} repeated RIDs.")
    return out


def _validate_inner_folds(
    inner_folds: Any, outer_train: set[int], where: str, n_inner: int
) -> None:
    """Inner folds must partition the outer train fold (train ∪ val, disjoint)."""
    if not isinstance(inner_folds, list) or len(inner_folds) != n_inner:
        raise ValueError(f"{where}: expected a list of {n_inner} inner folds.")
    covered: set[int] = set()
    n_val_total = 0
    for j, inner in enumerate(inner_folds):
        here = f"{where}, inner fold {j}"
        if not isinstance(inner, dict) or set(inner) != INNER_FOLD_KEYS:
            raise ValueError(f"{here}: keys must be {sorted(INNER_FOLD_KEYS)}.")
        train = _rid_set(inner["train_rids"], f"{here} train_rids")
        val = _rid_set(inner["val_rids"], f"{here} val_rids")
        if train & val:
            raise ValueError(
                f"{here}: {len(train & val)} subjects in both inner train and "
                "inner val."
            )
        if train | val != outer_train:
            raise ValueError(
                f"{here}: inner train ∪ val is not the outer train fold "
                f"({len((train | val) - outer_train)} subjects outside it, "
                f"{len(outer_train - (train | val))} missing)."
            )
        covered |= val
        n_val_total += len(val)
    if n_val_total != len(covered):
        raise ValueError(
            f"{where}: {n_val_total - len(covered)} subjects in more than one "
            "inner validation fold."
        )
    if covered != outer_train:
        raise ValueError(
            f"{where}: the inner validation folds miss "
            f"{len(outer_train - covered)} subjects of the outer train fold."
        )


def _validate_repetition(
    rep: int, folds: Any, *, n_outer: int, n_inner: int
) -> frozenset[int]:
    """Validate one repetition and return the set of subjects it splits."""
    where = f"Repetition {rep}"
    if not isinstance(folds, list) or len(folds) != n_outer:
        raise ValueError(f"{where}: expected a list of {n_outer} outer folds.")
    train_sets: list[set[int]] = []
    test_sets: list[set[int]] = []
    for k, fold in enumerate(folds):
        here = f"{where}, outer fold {k}"
        if not isinstance(fold, dict) or set(fold) != FOLD_KEYS:
            raise ValueError(f"{here}: keys must be {sorted(FOLD_KEYS)}.")
        if fold["outer_fold"] != k:
            raise ValueError(f"{here}: outer_fold is {fold['outer_fold']!r}.")
        if _rid_set(fold["val_rids"], f"{here} val_rids"):
            raise ValueError(
                f"{here}: val_rids must be empty (tuning uses the inner folds)."
            )
        train = _rid_set(fold["train_rids"], f"{here} train_rids")
        test = _rid_set(fold["test_rids"], f"{here} test_rids")
        if train & test:
            raise ValueError(
                f"{here}: {len(train & test)} subjects in both train and test."
            )
        _validate_inner_folds(fold["inner_folds"], train, here, n_inner)
        train_sets.append(train)
        test_sets.append(test)

    cohort = set().union(*test_sets)
    n_test_total = sum(len(t) for t in test_sets)
    if n_test_total != len(cohort):
        raise ValueError(
            f"{where}: {n_test_total - len(cohort)} subjects in more than one "
            "outer test fold."
        )
    for k, (train, test) in enumerate(zip(train_sets, test_sets, strict=True)):
        if train | test != cohort:
            raise ValueError(
                f"{where}, outer fold {k}: train ∪ test misses "
                f"{len(cohort - (train | test))} subjects of the repetition and "
                f"has {len((train | test) - cohort)} subjects in no outer test "
                "fold."
            )
    return frozenset(cohort)


def _test_partition(folds: Sequence[Fold]) -> frozenset[frozenset[int]]:
    """The outer test folds as a set of sets (fold order ignored)."""
    return frozenset(frozenset(int(r) for r in f["test_rids"]) for f in folds)


def validate_repeated_splits(
    splits_by_rep: Mapping[int, Any], *, n_outer: int, n_inner: int
) -> None:
    """Check the invariants every consumer of the splits relies on.

    For every repetition: ``n_outer`` folds with the single-split keys, empty
    ``val_rids``, RID lists of sorted Python ints without repeats, train and
    test disjoint, each subject in exactly one outer test fold, train ∪ test
    equal to the repetition's cohort in every fold, and ``n_inner`` inner
    folds that partition their outer train fold. Across repetitions: numbered
    ``1..R``, the same subjects in all of them, and pairwise different outer
    test partitions.

    Args:
        splits_by_rep: Repetition number → outer folds.
        n_outer: Expected outer folds per repetition.
        n_inner: Expected inner folds per outer fold.

    Raises:
        ValueError: On the first violated invariant (counts only, no RIDs).
    """
    reps = sorted(splits_by_rep)
    if not reps:
        raise ValueError("No repetitions to validate.")
    if reps != list(range(1, len(reps) + 1)):
        raise ValueError(f"Repetitions must be numbered 1..R; got {reps}.")
    cohort: frozenset[int] | None = None
    partitions: dict[int, frozenset[frozenset[int]]] = {}
    for rep in reps:
        rep_cohort = _validate_repetition(
            rep, splits_by_rep[rep], n_outer=n_outer, n_inner=n_inner
        )
        if cohort is None:
            cohort = rep_cohort
        elif rep_cohort != cohort:
            raise ValueError(
                f"Repetition {rep} splits {len(rep_cohort)} subjects, "
                f"{len(rep_cohort ^ cohort)} of them different from repetition "
                "1: every repetition must split the same cohort."
            )
        partitions[rep] = _test_partition(splits_by_rep[rep])
    for i, rep_a in enumerate(reps):
        for rep_b in reps[i + 1 :]:
            if partitions[rep_a] == partitions[rep_b]:
                raise ValueError(
                    f"Repetitions {rep_a} and {rep_b} have the same outer test "
                    "folds (ADR-0024 asks for different partitions)."
                )


# -----------------------------------------------------------------------------
# Files and config.
# -----------------------------------------------------------------------------


def repeated_split_paths(
    rep1_path: Path, rep_template: str, n_reps: int
) -> dict[int, Path]:
    """File of every repetition: ``rep1_path`` for 1, the template for ``r ≥ 2``.

    Args:
        rep1_path: The single-split file (``data/processed/cv_splits.pkl``).
        rep_template: Path with the :data:`REP_PLACEHOLDER` placeholder, e.g.
            ``.../cv_splits_rep{rep}.pkl``.
        n_reps: Number of repetitions.

    Returns:
        Repetition number → path.

    Raises:
        ValueError: If the template lacks the placeholder or ``n_reps < 1``.
    """
    if REP_PLACEHOLDER not in rep_template:
        raise ValueError(
            f"Repetition file template {rep_template!r} lacks {REP_PLACEHOLDER}."
        )
    if n_reps < 1:
        raise ValueError(f"n_reps must be at least 1, got {n_reps}.")
    paths = {1: Path(rep1_path)}
    for rep in range(2, n_reps + 1):
        paths[rep] = Path(rep_template.replace(REP_PLACEHOLDER, str(rep)))
    return paths


@dataclass(frozen=True)
class RepeatedSplitSpec:
    """The repeated-split settings of a composed config.

    Attributes:
        seeds: Seed of each repetition, in order (``seeds[0]`` = global seed).
        paths: Repetition number → split file.
        pinned_sha256: Repetition number → pinned sha256, or ``None`` if not
            pinned yet.
        n_outer: Outer folds per repetition.
        n_inner: Inner folds per outer fold.
        strat: Stratification key (ADR-0006).
    """

    seeds: tuple[int, ...]
    paths: dict[int, Path]
    pinned_sha256: dict[int, str | None]
    n_outer: int
    n_inner: int
    strat: str


def repeated_split_spec(cfg: DictConfig) -> RepeatedSplitSpec:
    """Read the repeated-split settings from a config composing base + data.

    Reads ``seed``, ``splits.{n_outer, n_inner, strat}``,
    ``splits.repeated.{seeds, sha256}`` and
    ``data.outputs.{cv_splits_pkl, cv_splits_rep_pkl}``.

    Args:
        cfg: A composed Hydra config (any script config that stacks
            ``base`` and ``data: adni``).

    Returns:
        The parsed settings.

    Raises:
        ValueError: If the seeds are empty or repeated, the first seed is not
            the global seed (repetition 1 is the single-split file, built
            with it), or the pinned hashes are malformed or misaligned.
    """
    splits_cfg = cfg.splits
    seeds = tuple(int(s) for s in splits_cfg.repeated.seeds)
    if not seeds:
        raise ValueError("splits.repeated.seeds is empty.")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"splits.repeated.seeds {list(seeds)} repeats a seed.")
    if seeds[0] != int(cfg.seed):
        raise ValueError(
            f"splits.repeated.seeds[0] = {seeds[0]} differs from the global seed "
            f"{int(cfg.seed)}: repetition 1 is cv_splits.pkl, which "
            "scripts/03b_make_splits.py builds with the global seed (ADR-0024)."
        )

    raw_pins = splits_cfg.repeated.get("sha256")
    pins: list[str | None]
    if raw_pins is None:
        pins = [None] * len(seeds)
    else:
        pins = [None if h is None else str(h) for h in raw_pins]
    if len(pins) != len(seeds):
        raise ValueError(
            f"splits.repeated.sha256 has {len(pins)} entries for "
            f"{len(seeds)} seeds."
        )
    for rep, pin in enumerate(pins, start=1):
        if pin is not None and not _SHA256_PATTERN.fullmatch(pin):
            raise ValueError(
                f"splits.repeated.sha256 entry {rep} is not a lowercase sha256."
            )

    paths = repeated_split_paths(
        Path(str(cfg.data.outputs.cv_splits_pkl)),
        str(cfg.data.outputs.cv_splits_rep_pkl),
        len(seeds),
    )
    return RepeatedSplitSpec(
        seeds=seeds,
        paths=paths,
        pinned_sha256=dict(enumerate(pins, start=1)),
        n_outer=int(splits_cfg.n_outer),
        n_inner=int(splits_cfg.n_inner),
        strat=str(splits_cfg.strat),
    )


def read_repeated_splits(
    paths: Mapping[int, Path],
    *,
    n_outer: int,
    n_inner: int,
    expected_sha256: Mapping[int, str | None] | None = None,
) -> RepeatedSplits:
    """Read split files, check their sha256 and validate them.

    Each file is read once: the hash is computed on the same bytes that are
    unpickled.

    Args:
        paths: Repetition number → split file.
        n_outer: Expected outer folds per repetition.
        n_inner: Expected inner folds per outer fold.
        expected_sha256: Repetition number → pinned sha256. A missing or
            ``None`` entry skips that file's hash check, with a warning.

    Returns:
        Repetition number → outer folds, in repetition order.

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If a hash differs from its pin, a file does not hold a list,
            or :func:`validate_repeated_splits` fails.
    """
    out: RepeatedSplits = {}
    for rep in sorted(paths):
        path = Path(paths[rep])
        if not path.exists():
            raise FileNotFoundError(
                f"Split file of repetition {rep} not found at {path}. Repetition 1 "
                "comes from scripts/03b_make_splits.py, repetitions 2+ from "
                "scripts/03e_make_repeated_splits.py."
            )
        data = path.read_bytes()
        pin = None if expected_sha256 is None else expected_sha256.get(rep)
        if pin is None:
            logger.warning(
                "Repetition %d: no pinned sha256, %s not verified.", rep, path.name
            )
        else:
            observed = hashlib.sha256(data).hexdigest()
            if observed != pin:
                raise ValueError(
                    f"Repetition {rep}: {path.name} has sha256 {observed}, the "
                    f"config pins {pin}. A stale copy, or splits regenerated with "
                    "another cohort or scikit-learn: do not use it (ADR-0024)."
                )
        obj = pickle.loads(data)
        if not isinstance(obj, list):
            raise ValueError(f"{path.name} does not hold a list of outer folds.")
        out[rep] = obj
    validate_repeated_splits(out, n_outer=n_outer, n_inner=n_inner)
    return out


def load_repeated_splits(cfg: DictConfig) -> RepeatedSplits:
    """Load and verify the repeated nested CV splits (ADR-0024).

    The entry point for every task that needs folds. Repetition 1 is
    ``data/processed/cv_splits.pkl``; repetitions ``r ≥ 2`` are
    ``cv_splits_rep{r}.pkl``. Each file must match the sha256 pinned in
    ``configs/base.yaml`` (``splits.repeated.sha256``) and pass
    :func:`validate_repeated_splits`.

    Args:
        cfg: A composed Hydra config that stacks ``base`` and ``data: adni``.

    Returns:
        Repetition number → the outer-fold dicts of that repetition, with keys
        ``outer_fold``, ``train_rids``, ``val_rids`` (empty), ``test_rids`` and
        ``inner_folds``.
    """
    spec = repeated_split_spec(cfg)
    splits_by_rep = read_repeated_splits(
        spec.paths,
        n_outer=spec.n_outer,
        n_inner=spec.n_inner,
        expected_sha256=spec.pinned_sha256,
    )
    logger.info(
        "Loaded %d repetitions × %d outer folds (seeds %s).",
        len(splits_by_rep),
        spec.n_outer,
        list(spec.seeds),
    )
    return splits_by_rep


# -----------------------------------------------------------------------------
# Summaries for the audit log (aggregates only).
# -----------------------------------------------------------------------------


def outer_test_labels(
    splits: Sequence[Fold], rids: Sequence[int]
) -> npt.NDArray[np.int64]:
    """Outer fold whose test set holds each RID of ``rids``, in that order.

    Raises:
        ValueError: If some RID is in no outer test fold.
    """
    fold_of: dict[int, int] = {}
    for fold in splits:
        for rid in fold["test_rids"]:
            fold_of[int(rid)] = int(fold["outer_fold"])
    n_missing = sum(int(r) not in fold_of for r in rids)
    if n_missing:
        raise ValueError(f"{n_missing} subjects are in no outer test fold.")
    return np.array([fold_of[int(r)] for r in rids], dtype=np.int64)


def repetition_agreement(splits_by_rep: Mapping[int, Sequence[Fold]]) -> pd.DataFrame:
    """Adjusted Rand index between the outer test folds of each pair of reps.

    0 means unrelated partitions, 1 identical ones (fold labels ignored).

    Returns:
        One row per pair: ``rep_a``, ``rep_b``, ``ari``, ``same_partition``.
    """
    reps = sorted(splits_by_rep)
    rids = sorted({int(r) for f in splits_by_rep[reps[0]] for r in f["test_rids"]})
    labels = {rep: outer_test_labels(splits_by_rep[rep], rids) for rep in reps}
    rows: list[dict[str, Any]] = []
    for i, rep_a in enumerate(reps):
        for rep_b in reps[i + 1 :]:
            rows.append(
                {
                    "rep_a": rep_a,
                    "rep_b": rep_b,
                    "ari": float(adjusted_rand_score(labels[rep_a], labels[rep_b])),
                    "same_partition": _test_partition(splits_by_rep[rep_a])
                    == _test_partition(splits_by_rep[rep_b]),
                }
            )
    return pd.DataFrame(rows, columns=["rep_a", "rep_b", "ari", "same_partition"])


def fold_composition(
    splits_by_rep: Mapping[int, Sequence[Fold]], frame: pd.DataFrame
) -> pd.DataFrame:
    """Stratum counts and rates of the train and test side of every outer fold.

    Args:
        splits_by_rep: Repetition number → outer folds.
        frame: RID-indexed frame with ``event`` and ``APOE4_carrier``.

    Returns:
        One row per (repetition, outer fold, side): ``n``, the counts of the
        four ADR-0006 strata ``e{event}_a{carrier}``, ``event_rate``,
        ``carrier_rate`` and ``max_abs_delta_pp``, the largest distance (in
        percentage points) between the fold's event rate, carrier rate or
        stratum shares and those of the whole cohort.
    """
    event = frame["event"].astype(int)
    carrier = frame["APOE4_carrier"].astype(int)
    global_event = float(event.mean())
    global_carrier = float(carrier.mean())
    global_cells = {
        (e, a): float(((event == e) & (carrier == a)).mean()) for e, a in _CELLS
    }
    rows: list[dict[str, Any]] = []
    for rep in sorted(splits_by_rep):
        for fold in splits_by_rep[rep]:
            for side in ("train", "test"):
                rids = list(fold[f"{side}_rids"])
                ev = event.loc[rids]
                ap = carrier.loc[rids]
                n = len(rids)
                row: dict[str, Any] = {
                    "rep": rep,
                    "outer_fold": int(fold["outer_fold"]),
                    "side": side,
                    "n": n,
                }
                deltas = [
                    float(ev.mean()) - global_event,
                    float(ap.mean()) - global_carrier,
                ]
                for e, a in _CELLS:
                    count = int(((ev == e) & (ap == a)).sum())
                    row[f"e{e}_a{a}"] = count
                    deltas.append(count / n - global_cells[(e, a)])
                row["event_rate"] = float(ev.mean())
                row["carrier_rate"] = float(ap.mean())
                row["max_abs_delta_pp"] = 100.0 * max(abs(d) for d in deltas)
                rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "FOLD_KEYS",
    "INNER_FOLD_KEYS",
    "REP_PLACEHOLDER",
    "Fold",
    "RepeatedSplitSpec",
    "RepeatedSplits",
    "build_strat_frame",
    "fold_composition",
    "load_repeated_splits",
    "make_repeated_splits",
    "outer_test_labels",
    "read_repeated_splits",
    "repeated_split_paths",
    "repeated_split_spec",
    "repetition_agreement",
    "serialize_splits",
    "splits_sha256",
    "validate_repeated_splits",
]
