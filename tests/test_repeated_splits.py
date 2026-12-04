"""Tests of the repeated nested CV splits (ADR-0024).

The split invariants run twice: on a synthetic 339-subject frame (always) and
on the real cohort (skipped when the ``data/interim`` parquets are absent, as
in ``tests/test_splits.py``). The hash test needs the real cohort, and the test
of the real split files skips until ``scripts/03e_make_repeated_splits.py`` has
written them. Assertion messages give counts, never RIDs.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import adjusted_rand_score

from tfm.data.repeated_splits import (
    RepeatedSplits,
    build_strat_frame,
    fold_composition,
    load_repeated_splits,
    make_repeated_splits,
    read_repeated_splits,
    repeated_split_paths,
    repeated_split_spec,
    repetition_agreement,
    serialize_splits,
    splits_sha256,
    validate_repeated_splits,
)
from tfm.data.splits import EXPECTED_COHORT_N, make_nested_cv_splits
from tfm.utils.io import project_root, save_pickle

_ROOT = Path(__file__).resolve().parents[1]
_COHORT_PARQUET = _ROOT / "data" / "interim" / "cohort.parquet"
_COVARIATES_PARQUET = _ROOT / "data" / "interim" / "covariates_baseline.parquet"
_CV_SPLITS_PKL = _ROOT / "data" / "processed" / "cv_splits.pkl"

# ADR-0024: seeds of repetitions 1 to 5 and the sha256 of repetition 1.
_SEEDS = (42, 43, 44, 45, 46)
_REP1_SHA256 = "2bed70036cf0f345617335622a7141c79590e97002d4ec05d1833d1832db67ed"
_N_OUTER = 5
_N_INNER = 3
_TOLERANCE_PP = 0.05  # ±5 pp tolerance, as in tests/test_splits.py.
# Two independent partitions of 339 subjects into 5 folds have an adjusted
# Rand index near 0 (sd about 0.02); identical ones have 1.
_MAX_ARI = 0.2


# -----------------------------------------------------------------------------
# Fixtures.
# -----------------------------------------------------------------------------


def _synthetic_frame(seed: int = 0) -> pd.DataFrame:
    """339 subjects with random RIDs, event and APOE4 carrier status."""
    rng = np.random.default_rng(seed)
    rids = np.sort(
        rng.choice(np.arange(1, 10_000), size=EXPECTED_COHORT_N, replace=False)
    )
    return pd.DataFrame(
        {
            "event": rng.integers(0, 2, size=EXPECTED_COHORT_N),
            "APOE4_carrier": rng.integers(0, 2, size=EXPECTED_COHORT_N),
        },
        index=pd.Index(rids.astype(np.int64), name="RID"),
    )


def _real_frame() -> pd.DataFrame:
    """The stratification frame of the real cohort; skips when the data are absent."""
    if not _COHORT_PARQUET.exists() or not _COVARIATES_PARQUET.exists():
        pytest.skip(
            "data/interim cohort or covariates parquet not present; run the cohort "
            "and covariate scripts first."
        )
    return build_strat_frame(_COHORT_PARQUET, _COVARIATES_PARQUET)


@pytest.fixture(scope="module", params=["synthetic", "real"])
def frame(request: pytest.FixtureRequest) -> pd.DataFrame:
    """Stratification frame, once synthetic and once from the real cohort."""
    return _synthetic_frame() if request.param == "synthetic" else _real_frame()


@pytest.fixture(scope="module")
def splits_by_rep(frame: pd.DataFrame) -> RepeatedSplits:
    """The five repetitions of ADR-0024 for ``frame``."""
    return make_repeated_splits(frame, _SEEDS, n_outer=_N_OUTER, n_inner=_N_INNER)


def _cohort(frame: pd.DataFrame) -> set[int]:
    return {int(r) for r in frame.index}


def _test_labels(folds: Sequence[dict[str, Any]], rids: Sequence[int]) -> list[int]:
    """Outer fold of each RID, computed here independently of the module."""
    fold_of = {r: int(f["outer_fold"]) for f in folds for r in f["test_rids"]}
    return [fold_of[r] for r in rids]


def _compose(config_name: str) -> DictConfig:
    """Compose a project config, priming ``${hydra:runtime.cwd}``."""
    config_dir = project_root() / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    return cfg


# -----------------------------------------------------------------------------
# Core tests of the repeated splits.
# -----------------------------------------------------------------------------


def test_rep1_matches_existing_hash(tmp_path: Path) -> None:
    """Seed 42 reproduces ``cv_splits.pkl`` byte for byte (ADR-0024 pin)."""
    frame = _real_frame()
    rep1 = make_repeated_splits(frame, _SEEDS)[1]

    assert rep1 == make_nested_cv_splits(
        frame, n_outer=_N_OUTER, n_inner=_N_INNER, seed=42
    )
    assert splits_sha256(rep1) == _REP1_SHA256
    # The serializer of the hash writes the same bytes as save_pickle.
    written = save_pickle(rep1, tmp_path / "cv_splits.pkl")
    assert written.read_bytes() == serialize_splits(rep1)
    assert hashlib.sha256(written.read_bytes()).hexdigest() == _REP1_SHA256
    if _CV_SPLITS_PKL.exists():
        on_disk = hashlib.sha256(_CV_SPLITS_PKL.read_bytes()).hexdigest()
        assert on_disk == _REP1_SHA256, "data/processed/cv_splits.pkl changed."


def test_repeated_splits_subject_level(
    frame: pd.DataFrame, splits_by_rep: RepeatedSplits
) -> None:
    """Folds hold subjects (one RID each), never visits, rows or positions."""
    cohort = _cohort(frame)
    for rep, folds in splits_by_rep.items():
        for fold in folds:
            where = f"rep {rep}, outer fold {fold['outer_fold']}"
            rid_lists = [fold["train_rids"], fold["test_rids"]]
            rid_lists += [
                inner[key]
                for inner in fold["inner_folds"]
                for key in ("train_rids", "val_rids")
            ]
            for rids in rid_lists:
                assert all(
                    isinstance(r, int) and not isinstance(r, bool) for r in rids
                ), f"{where}: RIDs must be Python int."
                assert len(set(rids)) == len(rids), f"{where}: repeated RIDs."
                assert set(rids) <= cohort, f"{where}: IDs outside the cohort."
            assert fold["val_rids"] == []
            train, test = set(fold["train_rids"]), set(fold["test_rids"])
            assert (
                not train & test
            ), f"{where}: {len(train & test)} subjects in train and test."
            assert train | test == cohort, f"{where}: train ∪ test != cohort."

    # A visit-level frame (same N, some RIDs twice) is refused.
    visits = pd.concat([frame.iloc[:-5], frame.iloc[:5]])
    assert len(visits) == EXPECTED_COHORT_N
    with pytest.raises(ValueError, match="unique"):
        make_repeated_splits(visits, _SEEDS)


def test_repeated_splits_cover_each_subject_once(
    frame: pd.DataFrame, splits_by_rep: RepeatedSplits
) -> None:
    """In every repetition each subject is in exactly one outer test fold."""
    cohort = _cohort(frame)
    assert sorted(splits_by_rep) == list(range(1, len(_SEEDS) + 1))
    for rep, folds in splits_by_rep.items():
        assert len(folds) == _N_OUTER
        counts = Counter(r for fold in folds for r in fold["test_rids"])
        assert (
            set(counts) == cohort
        ), f"rep {rep}: {len(cohort - set(counts))} subjects never in test."
        n_repeated = sum(c > 1 for c in counts.values())
        assert n_repeated == 0, f"rep {rep}: {n_repeated} subjects tested twice."
        assert sum(len(f["test_rids"]) for f in folds) == len(cohort)


def test_inner_folds_nest_in_outer_train(splits_by_rep: RepeatedSplits) -> None:
    """Inner folds partition their outer train fold and never touch its test."""
    for rep, folds in splits_by_rep.items():
        for fold in folds:
            where = f"rep {rep}, outer fold {fold['outer_fold']}"
            train, test = set(fold["train_rids"]), set(fold["test_rids"])
            assert len(fold["inner_folds"]) == _N_INNER
            val_counts: Counter[int] = Counter()
            for inner in fold["inner_folds"]:
                inner_train = set(inner["train_rids"])
                inner_val = set(inner["val_rids"])
                assert inner_train <= train and inner_val <= train, where
                assert not (inner_train | inner_val) & test, where
                assert not inner_train & inner_val, where
                assert inner_train | inner_val == train, where
                val_counts.update(inner_val)
            assert set(val_counts) == train, f"{where}: inner vals miss subjects."
            assert set(val_counts.values()) == {1}, f"{where}: inner vals overlap."


def test_repeated_splits_differ_between_seeds(
    frame: pd.DataFrame, splits_by_rep: RepeatedSplits
) -> None:
    """Different seeds give different, essentially unrelated partitions."""
    rids = sorted(_cohort(frame))
    agreement = repetition_agreement(splits_by_rep)
    assert len(agreement) == len(_SEEDS) * (len(_SEEDS) - 1) // 2
    for rep_a, rep_b in itertools.combinations(sorted(splits_by_rep), 2):
        part_a = {frozenset(f["test_rids"]) for f in splits_by_rep[rep_a]}
        part_b = {frozenset(f["test_rids"]) for f in splits_by_rep[rep_b]}
        assert part_a != part_b, f"reps {rep_a} and {rep_b} are identical."
        ari = adjusted_rand_score(
            _test_labels(splits_by_rep[rep_a], rids),
            _test_labels(splits_by_rep[rep_b], rids),
        )
        assert ari < _MAX_ARI, f"reps {rep_a} and {rep_b}: ARI {ari:.3f}."
        row = agreement.loc[
            (agreement["rep_a"] == rep_a) & (agreement["rep_b"] == rep_b)
        ]
        assert row["ari"].item() == pytest.approx(ari)
        assert not row["same_partition"].item()

    with pytest.raises(ValueError, match="repeat"):
        make_repeated_splits(frame, (42, 43, 42))


# -----------------------------------------------------------------------------
# Further properties.
# -----------------------------------------------------------------------------


def test_each_repetition_is_make_splits_with_its_seed(
    frame: pd.DataFrame, splits_by_rep: RepeatedSplits
) -> None:
    """Repetition r is make_nested_cv_splits with seed r, deterministically."""
    for rep, seed in enumerate(_SEEDS, start=1):
        fresh = make_nested_cv_splits(
            frame, n_outer=_N_OUTER, n_inner=_N_INNER, seed=seed
        )
        assert splits_by_rep[rep] == fresh
        assert splits_sha256(splits_by_rep[rep]) == splits_sha256(fresh)


def test_repeated_splits_stratified(
    frame: pd.DataFrame, splits_by_rep: RepeatedSplits
) -> None:
    """Per-fold rates stay within ±5 pp of the cohort in every repetition."""
    event, carrier = frame["event"], frame["APOE4_carrier"]
    global_rates = [float(event.mean()), float(carrier.mean())]
    cells = [(e, a) for e in (0, 1) for a in (0, 1)]
    global_rates += [float(((event == e) & (carrier == a)).mean()) for e, a in cells]
    composition = fold_composition(splits_by_rep, frame).set_index(
        ["rep", "outer_fold", "side"]
    )
    for rep, folds in splits_by_rep.items():
        for fold in folds:
            for side in ("train", "test"):
                rids = fold[f"{side}_rids"]
                ev, ap = event.loc[rids], carrier.loc[rids]
                rates = [float(ev.mean()), float(ap.mean())]
                rates += [float(((ev == e) & (ap == a)).mean()) for e, a in cells]
                gap = max(abs(r - g) for r, g in zip(rates, global_rates, strict=True))
                assert gap <= _TOLERANCE_PP, f"rep {rep} {side}: gap {gap:.4f}."
                row = composition.loc[(rep, fold["outer_fold"], side)]
                assert row["n"] == len(rids)
                assert sum(row[f"e{e}_a{a}"] for e, a in cells) == len(rids)
                assert row["max_abs_delta_pp"] == pytest.approx(100 * gap)


# -----------------------------------------------------------------------------
# Validation of loaded splits.
# -----------------------------------------------------------------------------


def _insert(rids: list[int], rid: int) -> list[int]:
    return sorted([*rids, rid])


def _remove(rids: list[int], rid: int) -> list[int]:
    return [r for r in rids if r != rid]


def _val_not_empty(s: RepeatedSplits) -> None:
    s[1][0]["val_rids"] = [s[1][0]["train_rids"][0]]


def _train_test_overlap(s: RepeatedSplits) -> None:
    fold = s[1][0]
    fold["train_rids"] = _insert(fold["train_rids"], fold["test_rids"][0])


def _inner_val_outside_train(s: RepeatedSplits) -> None:
    fold = s[1][0]
    inner = fold["inner_folds"][0]
    inner["val_rids"] = _insert(inner["val_rids"], fold["test_rids"][0])


def _inner_vals_overlap(s: RepeatedSplits) -> None:
    inner0, inner1 = s[1][0]["inner_folds"][:2]
    rid = inner0["val_rids"][0]
    inner1["train_rids"] = _remove(inner1["train_rids"], rid)
    inner1["val_rids"] = _insert(inner1["val_rids"], rid)


def _two_test_folds(s: RepeatedSplits) -> None:
    rid = s[1][0]["test_rids"][0]
    fold1 = s[1][1]
    fold1["train_rids"] = _remove(fold1["train_rids"], rid)
    fold1["test_rids"] = _insert(fold1["test_rids"], rid)
    for inner in fold1["inner_folds"]:
        inner["train_rids"] = _remove(inner["train_rids"], rid)
        inner["val_rids"] = _remove(inner["val_rids"], rid)


def _never_tested(s: RepeatedSplits) -> None:
    fold0 = s[1][0]
    fold0["test_rids"] = _remove(fold0["test_rids"], fold0["test_rids"][0])


def _numpy_rids(s: RepeatedSplits) -> None:
    s[1][0]["test_rids"] = [np.int64(r) for r in s[1][0]["test_rids"]]


def _unsorted(s: RepeatedSplits) -> None:
    s[1][0]["test_rids"] = s[1][0]["test_rids"][::-1]


def _missing_fold(s: RepeatedSplits) -> None:
    s[2].pop()


def _rep_gap(s: RepeatedSplits) -> None:
    s[6] = s.pop(5)


def _identical_reps(s: RepeatedSplits) -> None:
    s[2] = copy.deepcopy(s[1])


def _other_cohort(s: RepeatedSplits) -> None:
    s[2] = make_repeated_splits(_synthetic_frame(seed=1), [43])[1]


_CORRUPTIONS: dict[str, tuple[Callable[[RepeatedSplits], None], str]] = {
    "val_rids not empty": (_val_not_empty, "val_rids must be empty"),
    "train/test overlap": (_train_test_overlap, "both train and test"),
    "inner val outside outer train": (_inner_val_outside_train, "outer train"),
    "inner vals overlap": (_inner_vals_overlap, "more than one inner validation"),
    "subject in two test folds": (_two_test_folds, "more than one outer test"),
    "subject never tested": (_never_tested, "no outer test fold"),
    "numpy RIDs": (_numpy_rids, "Python int"),
    "unsorted RIDs": (_unsorted, "sorted"),
    "missing outer fold": (_missing_fold, "list of 5 outer folds"),
    "repetition numbering gap": (_rep_gap, "numbered"),
    "identical repetitions": (_identical_reps, "same outer test folds"),
    "different cohorts": (_other_cohort, "same cohort"),
}


@pytest.fixture(scope="module")
def synthetic_splits() -> RepeatedSplits:
    return make_repeated_splits(_synthetic_frame(), _SEEDS)


def test_validate_accepts_clean_splits(synthetic_splits: RepeatedSplits) -> None:
    validate_repeated_splits(synthetic_splits, n_outer=_N_OUTER, n_inner=_N_INNER)


@pytest.mark.parametrize("name", sorted(_CORRUPTIONS))
def test_validate_rejects_corrupted_splits(
    synthetic_splits: RepeatedSplits, name: str
) -> None:
    corrupt, message = _CORRUPTIONS[name]
    broken = copy.deepcopy(synthetic_splits)
    corrupt(broken)
    with pytest.raises(ValueError, match=message):
        validate_repeated_splits(broken, n_outer=_N_OUTER, n_inner=_N_INNER)


# -----------------------------------------------------------------------------
# Files and config.
# -----------------------------------------------------------------------------


def _write_reps(splits: RepeatedSplits, tmp_path: Path) -> dict[int, Path]:
    paths = repeated_split_paths(
        tmp_path / "cv_splits.pkl", str(tmp_path / "cv_splits_rep{rep}.pkl"), 5
    )
    for rep, folds in splits.items():
        save_pickle(folds, paths[rep])
    return paths


def _cfg(tmp_path: Path, pins: list[str | None]) -> DictConfig:
    """A config with the keys load_repeated_splits reads, pointing at tmp_path."""
    return OmegaConf.create(
        {
            "seed": _SEEDS[0],
            "splits": {
                "n_outer": _N_OUTER,
                "n_inner": _N_INNER,
                "strat": "event_x_apoe4_carrier",
                "repeated": {"seeds": list(_SEEDS), "sha256": pins},
            },
            "data": {
                "outputs": {
                    "cv_splits_pkl": str(tmp_path / "cv_splits.pkl"),
                    "cv_splits_rep_pkl": str(tmp_path / "cv_splits_rep{rep}.pkl"),
                }
            },
        }
    )


def test_read_repeated_splits_checks_hashes(
    synthetic_splits: RepeatedSplits, tmp_path: Path
) -> None:
    paths = _write_reps(synthetic_splits, tmp_path)
    assert [paths[r].name for r in (1, 2, 5)] == [
        "cv_splits.pkl",
        "cv_splits_rep2.pkl",
        "cv_splits_rep5.pkl",
    ]
    pins = {rep: splits_sha256(folds) for rep, folds in synthetic_splits.items()}
    loaded = read_repeated_splits(
        paths, n_outer=_N_OUTER, n_inner=_N_INNER, expected_sha256=pins
    )
    assert loaded == synthetic_splits

    with pytest.raises(ValueError, match="sha256"):
        read_repeated_splits(
            paths,
            n_outer=_N_OUTER,
            n_inner=_N_INNER,
            expected_sha256={**pins, 3: "0" * 64},
        )
    paths[4].unlink()
    with pytest.raises(FileNotFoundError):
        read_repeated_splits(paths, n_outer=_N_OUTER, n_inner=_N_INNER)


def test_load_repeated_splits_from_config(
    synthetic_splits: RepeatedSplits, tmp_path: Path
) -> None:
    _write_reps(synthetic_splits, tmp_path)
    pins: list[str | None] = [
        splits_sha256(synthetic_splits[rep]) for rep in sorted(synthetic_splits)
    ]
    assert load_repeated_splits(_cfg(tmp_path, pins)) == synthetic_splits

    # Unpinned files still load; a wrong pin does not.
    assert load_repeated_splits(_cfg(tmp_path, [None] * 5)) == synthetic_splits
    with pytest.raises(ValueError, match="sha256"):
        load_repeated_splits(_cfg(tmp_path, [*pins[:4], "f" * 64]))

    # Config errors are caught before any file is read.
    other_seed = _cfg(tmp_path, pins)
    other_seed.seed = 7
    with pytest.raises(ValueError, match="global seed"):
        repeated_split_spec(other_seed)
    with pytest.raises(ValueError, match="entries"):
        repeated_split_spec(_cfg(tmp_path, pins[:4]))
    with pytest.raises(ValueError, match="lowercase sha256"):
        repeated_split_spec(_cfg(tmp_path, [*pins[:4], "not-a-hash"]))
    duplicated = _cfg(tmp_path, pins)
    duplicated.splits.repeated.seeds = [42, 43, 43, 45, 46]
    with pytest.raises(ValueError, match="repeats"):
        repeated_split_spec(duplicated)


def test_project_config_pins_and_loads_real_splits() -> None:
    """The project config holds the ADR-0024 seeds and pins, and they load."""
    cfg = _compose("make_repeated_splits")
    spec = repeated_split_spec(cfg)
    assert spec.seeds == _SEEDS
    assert spec.seeds[0] == int(cfg.seed)
    assert spec.pinned_sha256[1] == _REP1_SHA256
    assert spec.paths[1].name == "cv_splits.pkl"
    assert [spec.paths[r].name for r in range(2, 6)] == [
        f"cv_splits_rep{r}.pkl" for r in range(2, 6)
    ]
    if not all(p.exists() for p in spec.paths.values()):
        pytest.skip("Split files absent: run scripts/03e_make_repeated_splits.py.")
    assert all(
        pin is not None for pin in spec.pinned_sha256.values()
    ), "Pin every sha256 of reports/logs/repeated_splits.txt in configs/base.yaml."
    splits = load_repeated_splits(cfg)
    assert sorted(splits) == [1, 2, 3, 4, 5]
    assert all(len(folds) == _N_OUTER for folds in splits.values())
