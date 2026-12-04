"""SomaScan loader tests (real-data integration).

Per ADR-0004 / ADR-0005 the loader inherits the Cruchaga lab post-QC matrix
as-is and applies only the structural ``Organism == 'Human'`` AND
``Type == 'Protein'`` filter. Re-creating the upstream QC under a synthetic
fixture would invent invariants the loader does not own; we therefore run
these tests directly against the real ADNI delivery and ``pytest.skip`` when
``ADNI_DATA_DIR`` or the cohort parquet is unavailable.
"""

from __future__ import annotations

import ast
import inspect
import os
import textwrap
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from tfm.data.preprocessing import (
    _apply_combat_params,
    _fit_combat_params,
    apply_combat,
    apply_median_imputer,
    apply_zscore,
    fit_median_imputer,
    fit_zscore,
    load_somascan,
    log2_transform,
)

_MATRIX_FILENAME = "CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv"
_MANIFEST_FILENAME = (
    "ADNI_Cruchaga_lab_CSF_SOMAscan7k_analyte_information_20_06_2023.csv"
)


def _adni_dir() -> Path | None:
    raw = os.environ.get("ADNI_DATA_DIR")
    if not raw:
        return None
    path = Path(raw)
    return path if path.exists() else None


def _cohort_parquet_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "interim" / "cohort.parquet"


def _required_files_present() -> bool:
    adni = _adni_dir()
    if adni is None:
        return False
    matrix = adni / "CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv"
    manifest = (
        adni / "ADNI_Cruchaga_lab_CSF_SOMAscan7k_analyte_information_20_06_2023.csv"
    )
    return matrix.exists() and manifest.exists() and _cohort_parquet_path().exists()


pytestmark = pytest.mark.skipif(
    not _required_files_present(),
    reason="ADNI_DATA_DIR, SomaScan files, or data/interim/cohort.parquet missing",
)


def _cfg() -> OmegaConf:
    adni = _adni_dir()
    assert adni is not None  # for type-checkers; pytestmark guards execution
    return OmegaConf.create(
        {
            "files": {
                "somascan_matrix": str(adni / _MATRIX_FILENAME),
                "somascan_manifest": str(adni / _MANIFEST_FILENAME),
            },
            "outputs": {
                "cohort_parquet": str(_cohort_parquet_path()),
            },
            "cohort": {
                "baseline_visit_code": "bl",
                "somascan_visit_col": "VISCODE2",
            },
        }
    )


@pytest.fixture(scope="module")
def loaded() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load once, share across the file (the CSV is ~30 MB)."""
    return load_somascan(_cfg())


@pytest.fixture(scope="module")
def cohort() -> pd.DataFrame:
    return pd.read_parquet(_cohort_parquet_path())


# -----------------------------------------------------------------------------
# Core loader tests.
# -----------------------------------------------------------------------------


def test_somascan_subject_count_matches_cohort(
    loaded: tuple[pd.DataFrame, pd.DataFrame], cohort: pd.DataFrame
) -> None:
    X, _ = loaded
    assert X.shape[0] == 339
    assert set(X.index.tolist()) == set(cohort["RID"].astype(int).tolist())


def test_somascan_analyte_count_is_7005(
    loaded: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    X, meta = loaded
    assert X.shape[1] == 7005
    assert meta.shape[0] == 7005


def test_no_non_human_analytes_in_matrix(
    loaded: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, meta = loaded
    assert meta["Organism"].astype(str).unique().tolist() == ["Human"]
    assert meta["Type"].astype(str).unique().tolist() == ["Protein"]


def test_index_is_rid_columns_are_seqid(
    loaded: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    X, _ = loaded
    assert X.index.name == "RID"
    assert X.columns.name in {"SeqId", None}
    # SeqIds in this delivery look like '10000-28' — digits, then a dash, then digits.
    bad = [c for c in X.columns if not isinstance(c, str)]
    assert not bad, f"Non-string column labels found: {bad[:5]}"
    sample = X.columns[:50].tolist()
    for label in sample:
        parts = label.split("-")
        assert len(parts) == 2, f"SeqId label {label!r} not in 'NNNN-NN' form"
        assert parts[0].isdigit() and parts[1].isdigit(), label


def test_matrix_in_rfu_not_log_scale(
    loaded: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    X, _ = loaded
    # RFU values are typically 100s–10,000s; log2 would be 5–15. Median of the
    # per-column medians >= 100 catches an accidental log application.
    per_column_median = X.median(axis=0)
    assert float(per_column_median.median()) >= 100.0


def test_no_imputation_applied(loaded: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    X, _ = loaded
    nan_rate = float(X.isna().to_numpy().mean())
    assert 0.015 <= nan_rate <= 0.025, (
        f"Observed NaN rate {nan_rate:.4f} outside expected ADR-0004 band "
        "[1.5%, 2.5%]; loader may have imputed or upstream QC changed."
    )


def test_multi_uniprot_aptamers_retained(
    loaded: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    X, meta = loaded
    multi_mask = (
        meta["UniProt"].astype("string").fillna("").str.contains(r"[|,]", regex=True)
    )
    multi_seq_ids = set(meta.index[multi_mask].astype(str).tolist())
    assert int(multi_mask.sum()) > 50, (
        f"Multi-UniProt aptamer count={int(multi_mask.sum())} (expected ≈ 78). "
        "ADR-0005 says these must be retained in the input matrix."
    )
    matrix_seq_ids = set(map(str, X.columns.tolist()))
    intersect = multi_seq_ids & matrix_seq_ids
    assert len(intersect) == int(multi_mask.sum()), (
        "Some multi-UniProt aptamers from the manifest are missing from the "
        "matrix columns — they must all be retained per ADR-0005."
    )


def test_ungeneable_aptamers_retained(
    loaded: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    X, meta = loaded
    gene = meta["EntrezGeneSymbol"].astype("string").str.strip()
    ungeneable_mask = gene.isna() | (gene == "") | (gene.str.lower() == "nan")
    ungeneable_seq_ids = set(meta.index[ungeneable_mask].astype(str).tolist())
    assert int(ungeneable_mask.sum()) > 5, (
        f"Ungeneable aptamer count={int(ungeneable_mask.sum())} "
        "(expected ≈ 15). ADR-0005 says these must be retained in the matrix."
    )
    matrix_seq_ids = set(map(str, X.columns.tolist()))
    assert ungeneable_seq_ids <= matrix_seq_ids, (
        "Ungeneable aptamers from the manifest are missing from the matrix "
        "columns — they must all be retained per ADR-0005."
    )


def test_load_is_idempotent(loaded: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    X1, meta1 = loaded
    X2, meta2 = load_somascan(_cfg())
    pd.testing.assert_frame_equal(X1, X2, check_like=False, check_exact=True)
    pd.testing.assert_frame_equal(meta1, meta2, check_like=False)


# -----------------------------------------------------------------------------
# Shared AST helper for the fold-agnosticity guards (loader and log2).
# -----------------------------------------------------------------------------


def _forbidden_attribute_calls_in_function(
    func: Callable[..., object], forbidden: Iterable[str]
) -> list[str]:
    """Return forbidden attribute accesses appearing in a function's body.

    Walks the AST of ``func`` and collects any ``ast.Attribute`` node whose
    ``attr`` matches ``forbidden``. The docstring statement is stripped before
    the walk so banned tokens listed inside docstrings (which we use to
    document what is forbidden) cannot trigger false positives.

    Args:
        func: Python callable whose source will be introspected.
        forbidden: Attribute names to flag (e.g. ``{"mean", "std", "median"}``).

    Returns:
        A list of every offending attribute name (with multiplicity, in
        traversal order); empty when the body is clean.
    """
    forbidden_set = set(forbidden)
    src = textwrap.dedent(inspect.getsource(func))
    tree = ast.parse(src)
    func_node = tree.body[0]
    assert isinstance(func_node, ast.FunctionDef)
    if (
        func_node.body
        and isinstance(func_node.body[0], ast.Expr)
        and isinstance(func_node.body[0].value, ast.Constant)
        and isinstance(func_node.body[0].value.value, str)
    ):
        func_node.body = func_node.body[1:]

    found: list[str] = []
    for node in ast.walk(func_node):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_set:
            found.append(node.attr)
    return found


# -----------------------------------------------------------------------------
# Anti-leakage guardrails: introspect the loader.
# -----------------------------------------------------------------------------


def test_loader_signature_is_fold_agnostic() -> None:
    sig = inspect.signature(load_somascan)
    forbidden = {"X_train", "X_test", "y_train", "y_test", "fold"}
    assert not (
        forbidden & set(sig.parameters)
    ), f"load_somascan must not accept fold-aware arguments; got {sig.parameters}."


def test_loader_source_does_not_compute_protein_statistics() -> None:
    """No ``.mean()`` / ``.std()`` / ``.median()`` / ``.fillna()`` / ``.fit()``
    call on protein columns inside the loader.

    Walks the AST so attribute accesses inside the docstring (which lists the
    banned tokens by design) cannot trigger false positives.
    """
    forbidden = {"mean", "std", "median", "fillna", "scale", "fit"}
    found = _forbidden_attribute_calls_in_function(load_somascan, forbidden)
    assert not found, (
        f"Forbidden attribute calls {sorted(set(found))} appear in "
        "load_somascan executable source — the loader must not fit any "
        "statistics on the protein matrix."
    )


# -----------------------------------------------------------------------------
# log2_transform — point-wise transform, fold-agnostic by design.
# -----------------------------------------------------------------------------


def _synthetic_positive_matrix(seed: int = 0) -> pd.DataFrame:
    """Small strictly-positive DataFrame shaped like a SomaScan slice."""
    rng = np.random.default_rng(seed)
    data = rng.uniform(low=0.1, high=5_000.0, size=(8, 6))
    frame = pd.DataFrame(
        data,
        index=pd.Index([100, 101, 102, 103, 104, 105, 106, 107], name="RID"),
        columns=pd.Index(
            [f"100{k}-1" for k in range(6)],
            name="SeqId",
        ),
    )
    return frame


def test_log2_invertible() -> None:
    X = _synthetic_positive_matrix(seed=1)
    out = log2_transform(X)
    recovered = np.power(2.0, out.to_numpy())
    np.testing.assert_allclose(recovered, X.to_numpy(), atol=1e-10)


def test_log2_preserves_shape() -> None:
    X = _synthetic_positive_matrix(seed=2)
    out = log2_transform(X)
    assert out.shape == X.shape
    assert list(out.index) == list(X.index)
    assert list(out.columns) == list(X.columns)
    assert out.index.name == X.index.name == "RID"
    assert out.columns.name == X.columns.name == "SeqId"


def test_log2_preserves_nan_pattern() -> None:
    X = _synthetic_positive_matrix(seed=3)
    X.iloc[0, 0] = np.nan
    X.iloc[2, 4] = np.nan
    X.iloc[7, 5] = np.nan
    out = log2_transform(X)
    nan_in = X.isna()
    nan_out = out.isna()
    assert bool((nan_in == nan_out).to_numpy().all())
    assert int(nan_out.to_numpy().sum()) == 3


def test_log2_rejects_nonpositive() -> None:
    X_zero = _synthetic_positive_matrix(seed=4)
    X_zero.iloc[1, 2] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        log2_transform(X_zero)

    X_neg = _synthetic_positive_matrix(seed=5)
    X_neg.iloc[3, 1] = -0.001
    with pytest.raises(ValueError, match="non-positive"):
        log2_transform(X_neg)


def test_log2_transform_signature_is_fold_agnostic() -> None:
    sig = inspect.signature(log2_transform)
    forbidden = {"X_train", "X_test", "y_train", "y_test", "fold"}
    assert not (forbidden & set(sig.parameters)), (
        "log2_transform must not accept fold-aware arguments; " f"got {sig.parameters}."
    )
    # Single positional DataFrame parameter — no `train`/`test` split, no
    # `fit`/`transform` pair.
    assert len(sig.parameters) == 1, (
        f"log2_transform should accept a single DataFrame argument; "
        f"got {list(sig.parameters)}."
    )


def test_log2_transform_source_does_not_compute_statistics() -> None:
    """No ``.mean()`` / ``.std()`` / ``.median()`` / ``.var()`` / ``.quantile()``
    / ``.min()`` / ``.max()`` / ``.fit()`` / ``.fit_transform()`` call inside
    ``log2_transform`` (anti-leakage / point-wise guarantee).
    """
    forbidden = {
        "mean",
        "std",
        "median",
        "var",
        "quantile",
        "min",
        "max",
        "fit",
        "fit_transform",
    }
    found = _forbidden_attribute_calls_in_function(log2_transform, forbidden)
    assert not found, (
        f"Forbidden attribute calls {sorted(set(found))} appear in "
        "log2_transform executable source — the transform must be strictly "
        "point-wise and compute no statistics across the matrix."
    )


# -----------------------------------------------------------------------------
# Parametric reference-based ComBat (ADR-0013 + ADR-0014).
# Synthetic-only fixtures: all five contract tests run on small matrices with
# explicit per-batch effects. The numerical-recovery test
# (`test_combat_recovers_synthetic_batch_effects`) is the ADR-0014 addition
# guarding the in-tree implementation against silent numerical regressions.
# -----------------------------------------------------------------------------


def _synthetic_combat_data(
    *,
    n_per_batch_train: dict[str, int],
    n_per_batch_test: dict[str, int],
    n_proteins: int = 50,
    gamma_by_batch: dict[str, float] | None = None,
    delta_by_batch: dict[str, float] | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict[str, np.ndarray]]:
    """Build a synthetic SomaScan-shaped fixture with explicit batch effects.

    Generates a baseline ``Y0`` matrix ``N(α_g, 1)`` over proteins and adds
    a per-batch additive ``γ_i`` and multiplicative ``δ_i`` effect:
    ``Y_{ijg} = Y0_{ijg} * δ_i + γ_i + α_g``. Per-batch ``γ`` and ``δ``
    can be passed in directly (used by the numerical-recovery test) or
    left to default values that produce a clearly visible batch
    structure for the contract tests.

    Args:
        n_per_batch_train: ``{plate_id: n_train}``; sample counts per
            plate in the synthetic train fold.
        n_per_batch_test: ``{plate_id: n_test}``; sample counts per
            plate in the synthetic test fold. May reference plates
            absent from ``n_per_batch_train`` to exercise the
            novel-batch policy.
        n_proteins: Width of the protein matrix.
        gamma_by_batch: Per-batch additive shift in original-data units
            (not Z-space). Defaults to deterministic batch-distinct
            values seeded from the batch label.
        delta_by_batch: Per-batch multiplicative scale on the noise term
            (positive). Defaults to 1.0 for the reference batch and
            slight perturbations elsewhere.
        seed: RNG seed.

    Returns:
        ``(X_train, batch_train, X_test, batch_test, truth)`` where
        ``truth`` carries the per-batch ``γ`` and ``δ`` vectors used to
        synthesize the data, indexed by batch label.
    """
    rng = np.random.default_rng(seed)
    seq_ids = pd.Index([f"S{k:04d}-1" for k in range(n_proteins)], name="SeqId")

    all_batches = sorted(set(n_per_batch_train) | set(n_per_batch_test))
    if gamma_by_batch is None:
        gamma_by_batch = {b: float(0.5 + 0.3 * i) for i, b in enumerate(all_batches)}
    if delta_by_batch is None:
        delta_by_batch = {b: float(1.0 + 0.15 * i) for i, b in enumerate(all_batches)}

    # Per-protein grand means and a base noise scale.
    alpha_per_protein = rng.normal(loc=10.0, scale=0.5, size=n_proteins)

    def _build_block(
        n: int, batch_label: str, rid_offset: int
    ) -> tuple[pd.DataFrame, pd.Series]:
        noise = rng.normal(loc=0.0, scale=1.0, size=(n, n_proteins))
        gamma_b = gamma_by_batch[batch_label]
        delta_b = delta_by_batch[batch_label]
        block = alpha_per_protein + delta_b * noise + gamma_b
        rids = list(range(rid_offset, rid_offset + n))
        df = pd.DataFrame(
            block,
            index=pd.Index(rids, name="RID"),
            columns=seq_ids,
        )
        labels = pd.Series(
            [batch_label] * n, index=df.index, dtype="string", name="plate_id"
        )
        return df, labels

    train_blocks: list[pd.DataFrame] = []
    train_batches: list[pd.Series] = []
    rid = 1000
    for b in sorted(n_per_batch_train):
        n = n_per_batch_train[b]
        if n <= 0:
            continue
        block, labels = _build_block(n, b, rid_offset=rid)
        train_blocks.append(block)
        train_batches.append(labels)
        rid += n

    test_blocks: list[pd.DataFrame] = []
    test_batches: list[pd.Series] = []
    rid = 5000
    for b in sorted(n_per_batch_test):
        n = n_per_batch_test[b]
        if n <= 0:
            continue
        block, labels = _build_block(n, b, rid_offset=rid)
        test_blocks.append(block)
        test_batches.append(labels)
        rid += n

    X_train = pd.concat(train_blocks, axis=0)
    batch_train = pd.concat(train_batches, axis=0)
    X_test = (
        pd.concat(test_blocks, axis=0) if test_blocks else pd.DataFrame(columns=seq_ids)
    )
    if test_blocks:
        batch_test = pd.concat(test_batches, axis=0)
    else:
        batch_test = pd.Series([], dtype="string", index=pd.Index([], name="RID"))

    truth = {
        "gamma": pd.Series(gamma_by_batch, name="gamma"),
        "delta": pd.Series(delta_by_batch, name="delta"),
        "alpha": alpha_per_protein,
    }
    return X_train, batch_train, X_test, batch_test, truth


def test_combat_no_leakage() -> None:
    """ADR-0014 gatekeeper: train-only fit must differ from a fit on the
    concatenated train+test data.

    The leakage scenario is constructed using the public ``apply_combat``
    on the concatenated matrix (treating the union as ``train``); the
    test then extracts the rows that correspond to the original test
    subjects from the leaky output. Train-only adjustments and leaky
    adjustments must differ measurably on the test rows — anything else
    would mean the test data influenced the fitted parameters.
    """
    X_train, batch_train, X_test, batch_test, _ = _synthetic_combat_data(
        n_per_batch_train={"A": 12, "B": 10, "C": 8},
        n_per_batch_test={"A": 4, "B": 3, "C": 3},
        n_proteins=80,
        seed=1,
    )

    _, X_test_train_only = apply_combat(X_train, batch_train, X_test, batch_test)

    # Leaky scenario: fit on the union. Use the public function and pull
    # the test rows out of the leaky train-side output.
    X_union = pd.concat([X_train, X_test], axis=0)
    batch_union = pd.concat([batch_train, batch_test], axis=0)
    # Minimal placeholder test partition (single row from the union).
    X_test_dummy = X_union.iloc[:1]
    batch_test_dummy = batch_union.iloc[:1]
    X_union_adj, _ = apply_combat(X_union, batch_union, X_test_dummy, batch_test_dummy)
    X_test_leaky = X_union_adj.loc[X_test.index]

    np.testing.assert_array_equal(
        X_test_train_only.index.to_numpy(), X_test.index.to_numpy()
    )
    are_close = np.allclose(
        X_test_train_only.to_numpy(), X_test_leaky.to_numpy(), atol=1e-6
    )
    assert not are_close, (
        "Train-only ComBat fit produced the same test output as a leaky "
        "fit on train+test. Anti-leakage contract is broken."
    )


def test_combat_novel_test_batch_global_shift_only() -> None:
    """Novel-test-plate samples must receive only the global shift.

    Under reference-anchored ComBat the implied global shift is zero,
    so novel-plate test rows pass through unchanged. The assertion is
    equivalent: the per-protein std of ``X_test_adj[C] - X_test[C]``
    across the C samples is zero (every C sample receives the same
    adjustment, namely no adjustment).
    """
    X_train, batch_train, _, _, _ = _synthetic_combat_data(
        n_per_batch_train={"A": 12, "B": 10},
        n_per_batch_test={"A": 0, "B": 0},
        n_proteins=60,
        seed=2,
    )
    X_test, batch_test, _, _, _ = _synthetic_combat_data(
        n_per_batch_train={"A": 4, "B": 4, "C": 5},
        n_per_batch_test={"A": 0, "B": 0, "C": 0},
        n_proteins=60,
        seed=3,
    )
    # Reuse `X_test` as the held-out matrix; rename batch label for clarity.
    X_test = X_test.copy()
    batch_test = batch_test.copy()

    _, X_test_adj = apply_combat(X_train, batch_train, X_test, batch_test)

    c_mask = batch_test == "C"
    delta_C = X_test_adj.loc[c_mask].to_numpy() - X_test.loc[c_mask].to_numpy()
    # Per-protein std across the C samples must be zero (each C sample
    # receives the same per-protein adjustment, namely zero).
    per_protein_std = delta_C.std(axis=0, ddof=0)
    assert np.allclose(per_protein_std, 0.0, atol=1e-10), (
        f"Novel-batch policy violated: per-protein std of (X_test_adj[C] − "
        f"X_test[C]) across C samples is not zero; max = {per_protein_std.max():.3e}"
    )
    # And the adjustment must in fact be zero (the global shift is zero
    # in the reference-anchored parametrization).
    assert np.allclose(delta_C, 0.0, atol=1e-10), (
        f"Novel-batch samples received a non-zero global shift "
        f"(max |Δ| = {np.max(np.abs(delta_C)):.3e}); expected exact "
        "identity under the reference-anchored parametrization."
    )

    # Non-novel test batches (A, B) must receive non-trivial adjustments.
    ab_mask = batch_test.isin(["A", "B"])
    delta_AB = X_test_adj.loc[ab_mask].to_numpy() - X_test.loc[ab_mask].to_numpy()
    assert np.max(np.abs(delta_AB)) > 1e-3, (
        "Train-plate test samples received a near-zero adjustment; "
        "either the fit failed or the synthetic batch effect is too "
        "subtle to detect."
    )


def test_combat_ref_batch_train_subjects_near_unchanged() -> None:
    """Train subjects on the reference batch must be exactly preserved.

    The reference-anchored parametrization fixes ``γ* = 0, δ²* = 1``
    for the reference batch; the inverse-standardization then maps
    ``Y_ref → Y_ref`` algebraically. Tolerance is ``1e-6`` (floating
    arithmetic, not infinite precision).
    """
    X_train, batch_train, _, _, _ = _synthetic_combat_data(
        n_per_batch_train={"A": 4, "REF": 20, "B": 6},
        n_per_batch_test={"A": 0, "REF": 0, "B": 0},
        n_proteins=70,
        seed=4,
    )
    # No test partition for this test; apply_combat still needs a placeholder.
    X_test_dummy = X_train.iloc[:0]
    batch_test_dummy = batch_train.iloc[:0]

    X_train_adj, _ = apply_combat(X_train, batch_train, X_test_dummy, batch_test_dummy)

    # Reference batch is the largest train plate by the default heuristic.
    params_attrs = X_train_adj.attrs["combat_params"]
    assert params_attrs["ref_batch"] == "REF"

    ref_mask = batch_train == "REF"
    np.testing.assert_allclose(
        X_train_adj.loc[ref_mask].to_numpy(),
        X_train.loc[ref_mask].to_numpy(),
        atol=1e-6,
    )


def test_combat_preserves_nan_pattern() -> None:
    """The output NaN mask must exactly match the input NaN mask
    (element-wise) for both train and test.
    """
    X_train, batch_train, X_test, batch_test, _ = _synthetic_combat_data(
        n_per_batch_train={"A": 10, "B": 9},
        n_per_batch_test={"A": 4, "B": 4},
        n_proteins=50,
        seed=5,
    )
    # Inject NaNs at known positions.
    X_train.iloc[0, 0] = np.nan
    X_train.iloc[3, 7] = np.nan
    X_train.iloc[15, 25] = np.nan
    X_test.iloc[1, 2] = np.nan
    X_test.iloc[5, 30] = np.nan

    X_train_adj, X_test_adj = apply_combat(X_train, batch_train, X_test, batch_test)

    assert np.array_equal(
        np.isnan(X_train_adj.to_numpy()), np.isnan(X_train.to_numpy())
    ), "Train NaN mask was altered by apply_combat."
    assert np.array_equal(
        np.isnan(X_test_adj.to_numpy()), np.isnan(X_test.to_numpy())
    ), "Test NaN mask was altered by apply_combat."


def test_combat_preserves_shape() -> None:
    """Trivial structural check: shape, index, columns, names preserved."""
    X_train, batch_train, X_test, batch_test, _ = _synthetic_combat_data(
        n_per_batch_train={"A": 10, "B": 10, "C": 10},
        n_per_batch_test={"A": 3, "B": 3, "C": 4},
        n_proteins=40,
        seed=6,
    )
    X_train_adj, X_test_adj = apply_combat(X_train, batch_train, X_test, batch_test)
    assert X_train_adj.shape == X_train.shape
    assert X_test_adj.shape == X_test.shape
    assert list(X_train_adj.index) == list(X_train.index)
    assert list(X_test_adj.index) == list(X_test.index)
    assert list(X_train_adj.columns) == list(X_train.columns)
    assert list(X_test_adj.columns) == list(X_test.columns)
    assert X_train_adj.index.name == X_train.index.name == "RID"
    assert X_test_adj.index.name == X_test.index.name == "RID"
    assert X_train_adj.columns.name == X_train.columns.name == "SeqId"
    assert X_test_adj.columns.name == X_test.columns.name == "SeqId"


def test_combat_recovers_synthetic_batch_effects() -> None:
    """ADR-0014 numerical-correctness guard.

    Generate data with explicit per-batch γ_i and δ_i, run ``apply_combat``,
    verify that the fitted γ̂_i and δ̂_i recover the truth within the
    shrinkage tolerance imposed by the EB prior. With a large protein
    width (G = 1,000) and moderate per-batch sample size (n = 50), the EB
    posteriors are concentrated near the data and the recovery should be
    tight; the test asserts a generous tolerance to avoid flakiness on
    different RNG seeds while still detecting any silent regression
    (e.g. a sign flip, a missing sigma division, a swapped batch).
    """
    n_proteins = 1_000
    gamma_truth = {"REF": 0.0, "BATCH_X": 1.5, "BATCH_Y": -0.8}
    delta_truth = {"REF": 1.0, "BATCH_X": 1.4, "BATCH_Y": 0.7}
    X_train, batch_train, _, _, _ = _synthetic_combat_data(
        n_per_batch_train={"REF": 80, "BATCH_X": 50, "BATCH_Y": 50},
        n_per_batch_test={"REF": 0, "BATCH_X": 0, "BATCH_Y": 0},
        n_proteins=n_proteins,
        gamma_by_batch=gamma_truth,
        delta_by_batch=delta_truth,
        seed=7,
    )
    X_test_dummy = X_train.iloc[:0]
    batch_test_dummy = batch_train.iloc[:0]
    X_train_adj, _ = apply_combat(
        X_train, batch_train, X_test_dummy, batch_test_dummy, ref_batch="REF"
    )

    params = X_train_adj.attrs["combat_params"]
    sigma = params["sigma"].to_numpy()
    # Recover γ̂ and δ̂ in original data units. In Z space γ* and δ²*
    # are dimensionless; the unscaled batch shift is ``σ · γ*`` and the
    # batch SD multiplier is ``δ*`` directly.
    for batch_label, gamma_true in gamma_truth.items():
        gstar_z = params["gamma_star"].loc[batch_label].to_numpy()
        dstar2_z = params["delta2_star"].loc[batch_label].to_numpy()
        # Average shift across proteins: σ · γ*. Compare to true γ
        # relative to the reference (γ_true − γ_ref).
        mean_shift = float(np.mean(sigma * gstar_z))
        expected_shift = gamma_true - gamma_truth["REF"]
        assert abs(mean_shift - expected_shift) < 0.20, (
            f"γ̂ recovery off for batch {batch_label}: "
            f"recovered mean shift = {mean_shift:.4f}, "
            f"expected ≈ {expected_shift:.4f}"
        )
        # Average δ* across proteins. Compare to true δ relative to
        # reference (δ_true / δ_ref).
        dstar = float(np.mean(np.sqrt(dstar2_z)))
        expected_dstar = delta_truth[batch_label] / delta_truth["REF"]
        assert abs(dstar - expected_dstar) < 0.25, (
            f"δ̂ recovery off for batch {batch_label}: "
            f"recovered mean δ* = {dstar:.4f}, "
            f"expected ≈ {expected_dstar:.4f}"
        )


def test_combat_signature_separates_train_and_test() -> None:
    """The public ``apply_combat`` signature must keep train and test in
    distinct positional arguments — never a single concatenated input.

    This is the ADR-0001 / ADR-0014 anti-leakage guard at the API level:
    a single-input version would be ambiguous about which rows the fit
    consumed and which rows received the transform.
    """
    sig = inspect.signature(apply_combat)
    params = list(sig.parameters)
    assert params[:4] == ["X_train", "batch_train", "X_test", "batch_test"], (
        f"apply_combat signature drifted; expected the first four "
        f"parameters to be (X_train, batch_train, X_test, batch_test); "
        f"got {params[:4]}."
    )
    # The private helpers must also expose the fit/transform separation.
    assert "X_train" in inspect.signature(_fit_combat_params).parameters
    assert "params" in inspect.signature(_apply_combat_params).parameters


# -----------------------------------------------------------------------------
# Train-fold-only per-protein median imputation (ADR-0016).
# Six contract tests on synthetic fixtures.
# `test_median_imputer_no_leakage` is the anti-leakage gatekeeper, modeled
# on `test_combat_no_leakage`.
# -----------------------------------------------------------------------------


def _synthetic_imputation_data(
    *,
    n_train: int = 30,
    n_test: int = 10,
    n_proteins: int = 40,
    nan_fraction_train: float = 0.05,
    nan_fraction_test: float = 0.05,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build matched train/test matrices with scattered NaN cells.

    Generates two RID-indexed, SeqId-columned float matrices in the
    log2-RFU range with explicit per-protein offsets so the train-fold
    medians and the union (train + test) medians genuinely differ —
    this is what gives ``test_median_imputer_no_leakage`` a non-trivial
    pass criterion. NaN cells are scattered uniformly at the requested
    fractions.

    Args:
        n_train: Train-fold sample count.
        n_test: Test-fold sample count.
        n_proteins: Width of the protein matrix.
        nan_fraction_train: Approximate NaN density in the train fold.
        nan_fraction_test: Approximate NaN density in the test fold.
        seed: RNG seed.

    Returns:
        ``(X_train, X_test)`` with shared column schema and a
        deliberate per-protein mean shift between train and test rows.
    """
    rng = np.random.default_rng(seed)
    seq_ids = pd.Index([f"S{k:04d}-1" for k in range(n_proteins)], name="SeqId")
    alpha = rng.normal(loc=10.0, scale=1.5, size=n_proteins)

    train_block = alpha + rng.normal(loc=0.0, scale=0.6, size=(n_train, n_proteins))
    # Shift the test block by per-protein offsets so the union median
    # differs measurably from the train-only median.
    test_shift = rng.normal(loc=0.0, scale=0.5, size=n_proteins) + 1.2
    test_block = (
        alpha + test_shift + rng.normal(loc=0.0, scale=0.6, size=(n_test, n_proteins))
    )

    train_nan_mask = rng.random(train_block.shape) < nan_fraction_train
    test_nan_mask = rng.random(test_block.shape) < nan_fraction_test
    train_block = np.where(train_nan_mask, np.nan, train_block)
    test_block = np.where(test_nan_mask, np.nan, test_block)

    train_rids = pd.Index(list(range(1000, 1000 + n_train)), name="RID")
    test_rids = pd.Index(list(range(5000, 5000 + n_test)), name="RID")
    X_train = pd.DataFrame(train_block, index=train_rids, columns=seq_ids)
    X_test = pd.DataFrame(test_block, index=test_rids, columns=seq_ids)
    return X_train, X_test


def test_median_imputer_no_nan_out() -> None:
    """`apply_median_imputer` output has zero NaN for both train and test."""
    X_train, X_test = _synthetic_imputation_data(seed=11)
    assert bool(X_train.isna().to_numpy().any())
    assert bool(X_test.isna().to_numpy().any())

    medians = fit_median_imputer(X_train)
    X_train_imp = apply_median_imputer(X_train, medians)
    X_test_imp = apply_median_imputer(X_test, medians)

    assert not bool(
        X_train_imp.isna().to_numpy().any()
    ), "apply_median_imputer left NaN cells in the train output."
    assert not bool(
        X_test_imp.isna().to_numpy().any()
    ), "apply_median_imputer left NaN cells in the test output."


def test_median_imputer_preserves_shape() -> None:
    """Input/output shapes, indices, columns, and names match for train and test."""
    X_train, X_test = _synthetic_imputation_data(seed=12)
    medians = fit_median_imputer(X_train)
    X_train_imp = apply_median_imputer(X_train, medians)
    X_test_imp = apply_median_imputer(X_test, medians)

    for original, imputed, label in (
        (X_train, X_train_imp, "train"),
        (X_test, X_test_imp, "test"),
    ):
        assert imputed.shape == original.shape, f"{label} shape changed."
        assert list(imputed.index) == list(original.index), f"{label} index drifted."
        assert list(imputed.columns) == list(
            original.columns
        ), f"{label} columns drifted."
        assert imputed.index.name == original.index.name == "RID"
        assert imputed.columns.name == original.columns.name == "SeqId"


def test_median_imputer_preserves_observed() -> None:
    """For non-NaN input cells, output value equals input value bit-for-bit."""
    X_train, X_test = _synthetic_imputation_data(seed=13)
    medians = fit_median_imputer(X_train)
    X_train_imp = apply_median_imputer(X_train, medians)
    X_test_imp = apply_median_imputer(X_test, medians)

    for original, imputed, label in (
        (X_train, X_train_imp, "train"),
        (X_test, X_test_imp, "test"),
    ):
        observed_mask = ~original.isna()
        original_values = original.to_numpy()[observed_mask.to_numpy()]
        imputed_values = imputed.to_numpy()[observed_mask.to_numpy()]
        np.testing.assert_array_equal(
            original_values,
            imputed_values,
            err_msg=f"{label}: observed cells were not preserved bit-for-bit.",
        )


def test_median_imputer_no_leakage() -> None:
    """ADR-0016 anti-leakage gatekeeper (mirrors test_combat_no_leakage).

    Fitting medians on the train fold only and applying them to test
    must produce a different result from fitting medians on
    ``train ∪ test`` and applying them to test. The synthetic fixture
    is constructed with deliberate per-protein offsets between train
    and test rows so the union medians are measurably different from
    the train-only medians at the NaN positions of the test fold.
    """
    X_train, X_test = _synthetic_imputation_data(
        n_train=40, n_test=15, n_proteins=80, seed=14
    )

    medians_train_only = fit_median_imputer(X_train)
    X_test_train_only = apply_median_imputer(X_test, medians_train_only)

    X_union = pd.concat([X_train, X_test], axis=0)
    medians_leaky = fit_median_imputer(X_union)
    X_test_leaky = apply_median_imputer(X_test, medians_leaky)

    # The two imputed test matrices must differ measurably. We compare
    # the cells that were NaN in `X_test` — those are the only cells
    # where the choice of medians has any effect.
    test_nan_mask = X_test.isna().to_numpy()
    assert bool(
        test_nan_mask.any()
    ), "Fixture invariant violated: test fold has no NaN to impute."

    train_only_imputed = X_test_train_only.to_numpy()[test_nan_mask]
    leaky_imputed = X_test_leaky.to_numpy()[test_nan_mask]
    are_close = np.allclose(train_only_imputed, leaky_imputed, atol=1e-6)
    assert not are_close, (
        "Train-only median imputation produced the same imputed cells "
        "in the test fold as a fit on train ∪ test. Anti-leakage "
        "contract is broken (ADR-0016)."
    )


def test_median_imputer_reproducible() -> None:
    """Same input → byte-identical output across two invocations."""
    X_train, X_test = _synthetic_imputation_data(seed=15)

    medians_a = fit_median_imputer(X_train)
    medians_b = fit_median_imputer(X_train)
    pd.testing.assert_series_equal(medians_a, medians_b, check_exact=True)

    X_test_a = apply_median_imputer(X_test, medians_a)
    X_test_b = apply_median_imputer(X_test, medians_b)
    pd.testing.assert_frame_equal(X_test_a, X_test_b, check_exact=True)


def test_median_imputer_all_nan_column_fallback() -> None:
    """All-NaN column in the train fold falls back to the global median and warns."""
    X_train, X_test = _synthetic_imputation_data(seed=16)
    bad_seqid = X_train.columns[3]
    X_train[bad_seqid] = np.nan  # Zero observed values in train for this column.

    with pytest.warns(UserWarning, match="zero observed values"):
        medians = fit_median_imputer(X_train)

    global_median = float(np.nanmedian(X_train.to_numpy()))
    assert not bool(
        medians.isna().any()
    ), "fit_median_imputer returned NaN medians despite the fallback contract."
    assert float(medians.loc[bad_seqid]) == pytest.approx(global_median), (
        f"Fallback median for {bad_seqid!r} = {float(medians.loc[bad_seqid])}, "
        f"expected global train-fold median {global_median}."
    )

    # And the apply phase still leaves no NaN in the output for this column.
    X_test_imp = apply_median_imputer(X_test, medians)
    assert not bool(
        X_test_imp[bad_seqid].isna().any()
    ), "apply_median_imputer left NaN in the all-NaN-trained column."


# -----------------------------------------------------------------------------
# Train-fold-only per-protein z-score normalization.
# Five contract tests on synthetic fixtures.
# `test_zscore_no_leakage` is the anti-leakage gatekeeper, modeled on
# `test_combat_no_leakage` / `test_median_imputer_no_leakage`. Inputs mimic
# the imputation output: dense (zero-NaN), post-imputation log2-RFU matrices.
# -----------------------------------------------------------------------------


def _synthetic_zscore_data(
    *,
    n_train: int = 30,
    n_test: int = 10,
    n_proteins: int = 40,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build matched dense (zero-NaN) train/test matrices for z-score tests.

    Generates two RID-indexed, SeqId-columned float matrices in the
    log2-RFU range with explicit per-protein means and scales, plus a
    deliberate per-protein mean/scale shift between train and test rows
    so the train-fold statistics genuinely differ from the union
    (train + test) statistics — this is what gives ``test_zscore_no_leakage``
    a non-trivial pass criterion. No NaN cells are introduced (the z-score
    consumes the dense imputation output).

    Args:
        n_train: Train-fold sample count.
        n_test: Test-fold sample count.
        n_proteins: Width of the protein matrix.
        seed: RNG seed.

    Returns:
        ``(X_train, X_test)`` with shared column schema, distinct
        per-protein means/scales, and a per-protein shift between the
        train and test rows.
    """
    rng = np.random.default_rng(seed)
    seq_ids = pd.Index([f"S{k:04d}-1" for k in range(n_proteins)], name="SeqId")
    alpha = rng.normal(loc=10.0, scale=1.5, size=n_proteins)
    scale = rng.uniform(low=0.3, high=2.0, size=n_proteins)

    train_block = alpha + scale * rng.normal(
        loc=0.0, scale=1.0, size=(n_train, n_proteins)
    )
    # Shift the test block by per-protein offsets and a distinct scale so
    # the union mean/sd differ measurably from the train-only mean/sd.
    test_shift = rng.normal(loc=0.0, scale=0.5, size=n_proteins) + 1.5
    test_scale = scale * 1.4
    test_block = (
        alpha
        + test_shift
        + test_scale * rng.normal(loc=0.0, scale=1.0, size=(n_test, n_proteins))
    )

    train_rids = pd.Index(list(range(1000, 1000 + n_train)), name="RID")
    test_rids = pd.Index(list(range(5000, 5000 + n_test)), name="RID")
    X_train = pd.DataFrame(train_block, index=train_rids, columns=seq_ids)
    X_test = pd.DataFrame(test_block, index=test_rids, columns=seq_ids)
    return X_train, X_test


def test_zscore_train_stats_correct() -> None:
    """Train post-transform has column means ≈ 0 and column sds ≈ 1 (1e-10)."""
    X_train, _ = _synthetic_zscore_data(seed=21)
    means, stds = fit_zscore(X_train)
    X_train_norm = apply_zscore(X_train, means, stds)

    col_means = X_train_norm.mean(axis=0).to_numpy()
    col_sds = X_train_norm.std(axis=0, ddof=0).to_numpy()
    assert np.all(np.abs(col_means) <= 1e-10), (
        f"Train post-transform column means not within ±1e-10 of 0; "
        f"max |mean| = {np.max(np.abs(col_means)):.3e}"
    )
    assert np.all(np.abs(col_sds - 1.0) <= 1e-10), (
        f"Train post-transform column sds not within ±1e-10 of 1; "
        f"max |sd - 1| = {np.max(np.abs(col_sds - 1.0)):.3e}"
    )


def test_zscore_preserves_shape() -> None:
    """Input/output shapes, indices, columns, and names match for train and test."""
    X_train, X_test = _synthetic_zscore_data(seed=22)
    means, stds = fit_zscore(X_train)
    X_train_norm = apply_zscore(X_train, means, stds)
    X_test_norm = apply_zscore(X_test, means, stds)

    for original, normalized, label in (
        (X_train, X_train_norm, "train"),
        (X_test, X_test_norm, "test"),
    ):
        assert normalized.shape == original.shape, f"{label} shape changed."
        assert list(normalized.index) == list(original.index), f"{label} index drifted."
        assert list(normalized.columns) == list(
            original.columns
        ), f"{label} columns drifted."
        assert normalized.index.name == original.index.name == "RID"
        assert normalized.columns.name == original.columns.name == "SeqId"
        assert not bool(
            normalized.isna().to_numpy().any()
        ), f"{label} output introduced NaN."


def test_zscore_no_leakage() -> None:
    """Anti-leakage gatekeeper (mirrors test_combat/median_imputer_no_leakage).

    Fitting z-score statistics on the train fold only and applying them
    to test must produce a different result from fitting on
    ``train ∪ test`` and applying to test. The synthetic fixture is
    constructed with deliberate per-protein mean/scale offsets between
    train and test rows so the union statistics are measurably different
    from the train-only statistics.
    """
    X_train, X_test = _synthetic_zscore_data(
        n_train=40, n_test=15, n_proteins=80, seed=23
    )

    means_train_only, stds_train_only = fit_zscore(X_train)
    X_test_train_only = apply_zscore(X_test, means_train_only, stds_train_only)

    X_union = pd.concat([X_train, X_test], axis=0)
    means_leaky, stds_leaky = fit_zscore(X_union)
    X_test_leaky = apply_zscore(X_test, means_leaky, stds_leaky)

    are_close = np.allclose(
        X_test_train_only.to_numpy(), X_test_leaky.to_numpy(), atol=1e-6
    )
    assert not are_close, (
        "Train-only z-score produced the same normalized test output as a "
        "fit on train ∪ test. Anti-leakage contract is broken."
    )


def test_zscore_handles_zero_variance() -> None:
    """A constant train column → exact zero column in the output (not NaN)."""
    X_train, X_test = _synthetic_zscore_data(seed=24)
    const_seqid = X_train.columns[5]
    X_train[const_seqid] = 7.0  # Zero variance across the train fold.

    means, stds = fit_zscore(X_train)
    assert (
        float(stds.loc[const_seqid]) == 0.0
    ), "Fixture invariant violated: constant column did not yield std == 0."

    X_train_norm = apply_zscore(X_train, means, stds)
    # Train side: the constant column is exactly the mean, normalized to 0.
    assert np.all(
        X_train_norm[const_seqid].to_numpy() == 0.0
    ), "Zero-variance train column was not emitted as an exact zero column."
    assert not bool(
        X_train_norm[const_seqid].isna().any()
    ), "Zero-variance column produced NaN (0/0) instead of a zero column."

    # Test side: even though test values differ from the train constant, the
    # zero-variance protection forces the whole column to zero (no inf/NaN).
    X_test_norm = apply_zscore(X_test, means, stds)
    assert np.all(
        X_test_norm[const_seqid].to_numpy() == 0.0
    ), "Zero-variance protection did not force the test column to zero."
    assert not bool(
        X_test_norm.isna().to_numpy().any()
    ), "Zero-variance protection left NaN in the test output."


def test_zscore_reproducible() -> None:
    """Same input → byte-identical output across two invocations."""
    X_train, X_test = _synthetic_zscore_data(seed=25)

    means_a, stds_a = fit_zscore(X_train)
    means_b, stds_b = fit_zscore(X_train)
    pd.testing.assert_series_equal(means_a, means_b, check_exact=True)
    pd.testing.assert_series_equal(stds_a, stds_b, check_exact=True)

    X_test_a = apply_zscore(X_test, means_a, stds_a)
    X_test_b = apply_zscore(X_test, means_b, stds_b)
    pd.testing.assert_frame_equal(X_test_a, X_test_b, check_exact=True)
