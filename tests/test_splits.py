"""Anti-leakage gatekeeper tests of the subject-level nested CV splits.

These five tests guard the subject-level nested CV split function against
every leakage mode the project's design has to rule out: a subject appearing
in both train and test, an outer test subject re-appearing inside that
fold's inner loop, a stratification axis drifting outside the ±5 pp band
that ADR-0006's 4-cell scheme commits to, and any source of non-determinism
that would make the saved ``data/processed/cv_splits.pkl`` non-reproducible.

Each test loads the canonical cohort + covariates parquets directly and
calls ``make_nested_cv_splits``
against the live N=339 cohort (ADR-0009). The tests *do not* read the
cached pickle artifact: they validate the function, not a frozen result.

These tests are the project's anti-leakage gatekeeper: do not weaken them.
If a test is hard to satisfy, fix the function — not the test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from tfm.data.splits import EXPECTED_COHORT_N, make_nested_cv_splits

_INTERIM_DIR = Path(__file__).resolve().parents[1] / "data" / "interim"
_COHORT_PARQUET = _INTERIM_DIR / "cohort.parquet"
_COVARIATES_PARQUET = _INTERIM_DIR / "covariates_baseline.parquet"

_SEED = 42
_N_OUTER = 5
_N_INNER = 3
_TOLERANCE_PP = 0.05  # ±5 percentage points (ADR-0006).


def _load_strat_df() -> pd.DataFrame:
    """Load cohort + covariates and produce the ``event × APOE4_carrier`` frame.

    Returns a dataframe indexed by ``RID`` with columns ``event`` and
    ``APOE4_carrier``. Skips the test module when the parquets are absent.
    """
    if not _COHORT_PARQUET.exists() or not _COVARIATES_PARQUET.exists():
        pytest.skip(
            "data/interim cohort or covariates parquet not present; "
            "run `01_build_cohort.py` and `01b_extract_covariates.py` "
            "before exercising the split tests."
        )

    cohort = pd.read_parquet(_COHORT_PARQUET)
    covariates = pd.read_parquet(_COVARIATES_PARQUET)

    merged = cohort[["RID", "event"]].merge(
        covariates[["RID", "apoe4"]],
        on="RID",
        how="inner",
        validate="1:1",
    )

    if merged["apoe4"].isna().any():
        pytest.skip(
            "APOE4 column contains NaN values; cannot derive APOE4_carrier "
            "deterministically. Inspect the baseline covariates."
        )

    merged["APOE4_carrier"] = (merged["apoe4"].astype(int) >= 1).astype(int)
    merged["event"] = merged["event"].astype(int)
    return merged[["RID", "event", "APOE4_carrier"]].set_index("RID").sort_index()


@pytest.fixture(scope="module")
def cohort_strat() -> pd.DataFrame:
    """Cohort with stratification columns, indexed by RID. Module-scoped."""
    return _load_strat_df()


@pytest.fixture(scope="module")
def splits(cohort_strat: pd.DataFrame) -> list[dict]:
    """Reusable splits computed once per module run."""
    return make_nested_cv_splits(
        cohort_strat,
        n_outer=_N_OUTER,
        n_inner=_N_INNER,
        seed=_SEED,
    )


# -----------------------------------------------------------------------------
# Mandatory anti-leakage tests.
# -----------------------------------------------------------------------------


def test_no_subject_in_train_and_test(splits: list[dict]) -> None:
    """No RID appears in both train and test of the same fold."""
    for fold in splits:
        train = set(fold["train_rids"])
        test = set(fold["test_rids"])
        val = set(fold["val_rids"])

        assert train.isdisjoint(test), (
            f"Outer fold {fold['outer_fold']}: train∩test = " f"{sorted(train & test)}"
        )
        assert val.isdisjoint(test), (
            f"Outer fold {fold['outer_fold']}: val∩test = " f"{sorted(val & test)}"
        )

        for inner_idx, inner in enumerate(fold["inner_folds"]):
            inner_train = set(inner["train_rids"])
            inner_val = set(inner["val_rids"])

            assert inner_train.isdisjoint(inner_val), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"train∩val = {sorted(inner_train & inner_val)}"
            )
            assert inner_train.issubset(train), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"inner_train escaped outer_train at RIDs "
                f"{sorted(inner_train - train)}"
            )
            assert inner_val.issubset(train), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"inner_val escaped outer_train at RIDs "
                f"{sorted(inner_val - train)}"
            )


def test_all_subjects_covered(splits: list[dict], cohort_strat: pd.DataFrame) -> None:
    """Union of outer test sets equals the cohort; each RID appears once."""
    all_test_rids: list[int] = []
    for fold in splits:
        all_test_rids.extend(fold["test_rids"])

    assert len(all_test_rids) == EXPECTED_COHORT_N, (
        f"Outer test partitions sum to {len(all_test_rids)} RIDs, "
        f"expected {EXPECTED_COHORT_N} (ADR-0009)."
    )
    assert len(set(all_test_rids)) == EXPECTED_COHORT_N, (
        f"Some RIDs appear in multiple outer test sets; duplicates: "
        f"{sorted({r for r in all_test_rids if all_test_rids.count(r) > 1})}"
    )

    cohort_rids = set(int(r) for r in cohort_strat.index.tolist())
    assert set(all_test_rids) == cohort_rids, (
        "Outer test union does not match cohort RID set; symmetric difference: "
        f"{sorted(cohort_rids.symmetric_difference(set(all_test_rids)))}"
    )


def test_inner_splits_respect_outer_train(splits: list[dict]) -> None:
    """Every inner train/val RID lives inside the parent outer train set."""
    for fold in splits:
        train = set(fold["train_rids"])
        test = set(fold["test_rids"])
        val = set(fold["val_rids"])

        for inner_idx, inner in enumerate(fold["inner_folds"]):
            inner_train = set(inner["train_rids"])
            inner_val = set(inner["val_rids"])

            assert inner_train.issubset(train), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"inner_train ⊄ outer_train; rogue RIDs: "
                f"{sorted(inner_train - train)}"
            )
            assert inner_val.issubset(train), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"inner_val ⊄ outer_train; rogue RIDs: "
                f"{sorted(inner_val - train)}"
            )

            assert inner_train.isdisjoint(test), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"inner_train touches outer_test at "
                f"{sorted(inner_train & test)}"
            )
            assert inner_val.isdisjoint(test), (
                f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                f"inner_val touches outer_test at "
                f"{sorted(inner_val & test)}"
            )

            if val:
                assert inner_train.isdisjoint(val), (
                    f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                    f"inner_train touches outer_val."
                )
                assert inner_val.isdisjoint(val), (
                    f"Outer fold {fold['outer_fold']}, inner {inner_idx}: "
                    f"inner_val touches outer_val."
                )


def test_stratification_approximate_4_cells(
    splits: list[dict], cohort_strat: pd.DataFrame
) -> None:
    """Per-fold rates stay within ±5 pp of the global rates.

    Covers three axes: marginal event rate, marginal APOE4_carrier rate,
    and the four joint cells (event ∈ {0,1}) × (APOE4_carrier ∈ {0,1}).
    Checked on both the train side and the test side of every outer fold.
    """
    global_event = float(cohort_strat["event"].mean())
    global_apoe = float(cohort_strat["APOE4_carrier"].mean())

    global_cell: dict[tuple[int, int], float] = {}
    for ev in (0, 1):
        for ap in (0, 1):
            mask = (cohort_strat["event"] == ev) & (cohort_strat["APOE4_carrier"] == ap)
            global_cell[(ev, ap)] = float(mask.mean())

    for fold in splits:
        for side, rid_list in (
            ("train", fold["train_rids"]),
            ("test", fold["test_rids"]),
        ):
            subset = cohort_strat.loc[rid_list]

            ev_rate = float(subset["event"].mean())
            ap_rate = float(subset["APOE4_carrier"].mean())

            assert abs(ev_rate - global_event) <= _TOLERANCE_PP, (
                f"Outer fold {fold['outer_fold']} {side}: "
                f"event rate {ev_rate:.4f} deviates "
                f"{ev_rate - global_event:+.4f} from global "
                f"{global_event:.4f} (> ±{_TOLERANCE_PP} pp)."
            )
            assert abs(ap_rate - global_apoe) <= _TOLERANCE_PP, (
                f"Outer fold {fold['outer_fold']} {side}: "
                f"APOE4_carrier rate {ap_rate:.4f} deviates "
                f"{ap_rate - global_apoe:+.4f} from global "
                f"{global_apoe:.4f} (> ±{_TOLERANCE_PP} pp)."
            )

            for (ev, ap), p_global in global_cell.items():
                mask = (subset["event"] == ev) & (subset["APOE4_carrier"] == ap)
                p_fold = float(mask.mean())
                assert abs(p_fold - p_global) <= _TOLERANCE_PP, (
                    f"Outer fold {fold['outer_fold']} {side}: cell "
                    f"(event={ev}, APOE4_carrier={ap}) proportion "
                    f"{p_fold:.4f} deviates {p_fold - p_global:+.4f} from "
                    f"global {p_global:.4f} (> ±{_TOLERANCE_PP} pp)."
                )


def test_reproducible(cohort_strat: pd.DataFrame) -> None:
    """Two calls with the same seed yield byte-identical splits."""
    splits_a = make_nested_cv_splits(
        cohort_strat, n_outer=_N_OUTER, n_inner=_N_INNER, seed=_SEED
    )
    splits_b = make_nested_cv_splits(
        cohort_strat, n_outer=_N_OUTER, n_inner=_N_INNER, seed=_SEED
    )

    # Direct structural equality: same RIDs in same order.
    assert splits_a == splits_b, (
        "Two runs with the same seed produced different splits "
        "(structural inequality)."
    )

    # Cross-check by hashing a canonical JSON serialization. JSON sorts the
    # dict keys; the lists inside are already sorted ascending by the
    # function's contract.
    def _hash(obj: list[dict]) -> str:
        return hashlib.sha256(
            json.dumps(obj, sort_keys=True).encode("utf-8")
        ).hexdigest()

    assert _hash(splits_a) == _hash(
        splits_b
    ), "JSON-canonical SHA-256 hashes differ across runs with the same seed."
