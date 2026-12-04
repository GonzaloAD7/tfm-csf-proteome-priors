"""Tests of the dominant-axis diagnostic (outcome-free).

The functions of :mod:`tfm.evaluation.dominant_axis` are checked against
independent computations (scikit-learn PCA, ``numpy.corrcoef``, hand-built
masks). ``test_dominant_axis_reads_no_outcome`` runs the whole
``scripts/04b_dominant_axis.py`` on a synthetic project whose covariates table
and cohort file hold outcome columns, and asserts that none of them is read.
The last test reads the real summary table (aggregates only) and skips when it
is absent. Assertion messages give counts, never RIDs.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from omegaconf import DictConfig, OmegaConf
from sklearn.decomposition import PCA

from tfm.data.masks import (
    degree_strata,
    permute_mask_within_strata,
    protein_degrees,
    save_mask_npz,
)
from tfm.data.preprocessing import fit_remove_pc1
from tfm.data.repeated_splits import make_repeated_splits, serialize_splits
from tfm.data.splits import EXPECTED_COHORT_N
from tfm.evaluation.dominant_axis import (
    BIOMARKER_COLUMNS,
    ID_COLUMN,
    abs_pearson,
    diagnostic_rows,
    fold_dominant_axis,
    is_outcome_column,
    log_biomarkers_for,
    node_coherence,
    node_pc1_abs_corr,
    node_scores,
    principal_axes,
    read_csf_biomarkers,
    summarize_nodes,
)

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "04b_dominant_axis.py"
_REAL_TABLE = _ROOT / "reports" / "tables" / "dominant_axis.csv"
_SEEDS = (42, 43, 44, 45, 46)
# Columns an outcome-reading bug would pick up (cohort and decline tables).
_OUTCOME_COLUMNS = ("event", "time_to_event_days", "converted", "DXCHANGE")


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


def _factor_matrix(
    n: int = 120, p: int = 24, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Matrix with one dominant factor plus noise; returns (X, factor)."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=n)
    loading = rng.uniform(0.3, 1.2, size=p)
    X = np.outer(factor, loading) + rng.normal(size=(n, p))
    return X, factor


def _random_mask(p: int, k: int, size: int, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    dense = np.zeros((p, k), dtype=bool)
    for j in range(k):
        dense[rng.choice(p, size=size, replace=False), j] = True
    return sp.csr_matrix(dense)


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the script as a module (registered only for this test)."""
    spec = importlib.util.spec_from_file_location("dominant_axis_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------------------------
# Pure functions.
# -----------------------------------------------------------------------------


def test_principal_axes_matches_pca() -> None:
    """Variance shares and PC1 scores equal scikit-learn's PCA (up to sign)."""
    X, _ = _factor_matrix()
    axes = principal_axes(X, 5)
    pca = PCA(n_components=5, svd_solver="full").fit(X)

    np.testing.assert_allclose(
        axes.explained_variance_ratio, pca.explained_variance_ratio_, atol=1e-12
    )
    ref = pca.transform(X)[:, 0]
    sign = np.sign(ref @ axes.pc1_scores)
    np.testing.assert_allclose(axes.pc1_scores, sign * ref, atol=1e-10)
    # Same PC1 share and direction as the fold pipeline's PC1 removal.
    pc1 = fit_remove_pc1(pd.DataFrame(X))
    assert axes.explained_variance_ratio[0] == pytest.approx(
        pc1.explained_variance_ratio, abs=1e-12
    )
    np.testing.assert_allclose(axes.pc1_loadings, pc1.loadings.to_numpy(), atol=1e-12)


def test_principal_axes_rejects_bad_input() -> None:
    X, _ = _factor_matrix(n=10, p=4)
    with pytest.raises(ValueError, match="n_components"):
        principal_axes(X, 5)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        principal_axes(X, 2)
    with pytest.raises(ValueError, match="zero variance"):
        principal_axes(np.ones((5, 3)), 1)


def test_abs_pearson_is_sign_free() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=50)
    b = 0.5 * a + rng.normal(size=50)
    r = float(np.corrcoef(a, b)[0, 1])
    assert abs_pearson(a, b) == pytest.approx(abs(r), abs=1e-12)
    assert abs_pearson(a, -b) == pytest.approx(abs(r), abs=1e-12)
    with pytest.raises(ValueError, match="constant"):
        abs_pearson(a, np.ones(50))


def test_node_scores_and_pc1_corr_match_loop() -> None:
    """Node score = mean of its proteins; |corr| equals a corrcoef loop."""
    X, _ = _factor_matrix(p=20)
    M = _random_mask(20, 6, 5, seed=2)
    pc1 = principal_axes(X, 1).pc1_scores
    scores = node_scores(X, M)
    corr = node_pc1_abs_corr(X, M, pc1)
    dense = M.toarray()
    for j in range(dense.shape[1]):
        expected = X[:, dense[:, j]].mean(axis=1)
        np.testing.assert_allclose(scores[:, j], expected, atol=1e-12)
        assert corr[j] == pytest.approx(
            abs(np.corrcoef(expected, pc1)[0, 1]), abs=1e-12
        )


def test_node_coherence_known_cases() -> None:
    """Collinear proteins give 1, orthogonal equal-variance ones 1/c; PCA agrees."""
    rng = np.random.default_rng(3)
    n = 60
    f = rng.normal(size=n)
    collinear = np.column_stack([f, 2.0 * f + 1.0, -0.5 * f])
    noise = rng.normal(size=(n, 5))
    X = np.hstack([collinear, noise])
    M = np.zeros((X.shape[1], 3), dtype=bool)
    M[[0, 1, 2], 0] = True
    M[[3, 4, 5, 6, 7], 1] = True
    M[[2], 2] = True  # single-protein node
    h = node_coherence(X, M)
    assert h[0] == pytest.approx(1.0, abs=1e-12)
    expected = PCA(n_components=1).fit(X[:, 3:8]).explained_variance_ratio_[0]
    assert h[1] == pytest.approx(expected, abs=1e-12)
    assert h[2] == pytest.approx(1.0)

    # Centered, orthonormal columns (left singular vectors of a centered
    # matrix): equal variance, no shared direction, so h = 1/c.
    Z = rng.normal(size=(n, 4))
    ortho = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)[0]
    h_ortho = node_coherence(ortho, np.ones((4, 1), dtype=bool))
    assert h_ortho[0] == pytest.approx(0.25, abs=1e-12)


def test_mask_checks() -> None:
    X, _ = _factor_matrix(p=10)
    with pytest.raises(ValueError, match="rows"):
        node_scores(X, np.ones((9, 2), dtype=bool))
    empty = np.zeros((10, 2), dtype=bool)
    empty[:3, 0] = True
    with pytest.raises(ValueError, match="no protein"):
        node_coherence(X, empty)


def test_diagnostic_rows_pool_nodes_across_masks() -> None:
    """The pooled row's quartiles are those of the concatenated node values."""
    X, factor = _factor_matrix(n=80, p=30)
    rids = list(range(500, 580))
    frame = pd.DataFrame(X, index=pd.Index(rids, name="RID"))
    log_bio = pd.DataFrame(
        {"ttau": factor + 0.1, "ptau181": -factor},
        index=pd.Index(rids),
    )
    masks = {f"m{k}": _random_mask(30, 5, 6, seed=k) for k in range(3)}
    diag = fold_dominant_axis(frame, log_bio, masks, n_components=3)
    rows = diagnostic_rows(diag, {"m0": ["m0"], "pooled": ["m1", "m2"]}, threshold=0.5)
    assert [r["mask"] for r in rows] == ["m0", "pooled"]
    pooled = rows[1]
    corr = np.concatenate([diag.node_pc1["m1"], diag.node_pc1["m2"]])
    coh = np.concatenate([diag.coherence["m1"], diag.coherence["m2"]])
    q = np.percentile(corr, [25, 50, 75])
    assert (pooled["node_pc1_q25"], pooled["node_pc1_q50"], pooled["node_pc1_q75"]) == (
        pytest.approx(q[0]),
        pytest.approx(q[1]),
        pytest.approx(q[2]),
    )
    assert pooled["node_pc1_frac_gt"] == pytest.approx(float(np.mean(corr > 0.5)))
    assert pooled["coherence_q50"] == pytest.approx(float(np.median(coh)))
    assert pooled["n_nodes"] == 10 and pooled["n_masks"] == 2
    # Fold-level values repeat on every row; |r| is sign-free.
    assert rows[0]["var_pc1"] == rows[1]["var_pc1"]
    assert rows[0]["abs_r_log_ttau"] == pytest.approx(
        rows[0]["abs_r_log_ptau181"], abs=1e-12
    )
    assert summarize_nodes(corr)["q50"] == pytest.approx(q[1])
    with pytest.raises(ValueError, match="train RIDs"):
        fold_dominant_axis(frame, log_bio.iloc[::-1], masks, n_components=3)


def test_read_csf_biomarkers_contract(tmp_path: Path) -> None:
    """Only RID and the biomarkers are loaded; bad values and outcomes refused."""
    path = tmp_path / "cov.parquet"
    frame = pd.DataFrame(
        {
            ID_COLUMN: [1, 2, 3],
            "ttau": [200.0, 250.0, 300.0],
            "ptau181": [20.0, 25.0, 30.0],
            "event": [1, 0, 1],
        }
    )
    frame.to_parquet(path)
    out = read_csf_biomarkers(path)
    assert list(out.columns) == list(BIOMARKER_COLUMNS)
    logged = log_biomarkers_for([3, 1], out)
    np.testing.assert_allclose(logged["ttau"], np.log([300.0, 200.0]))
    with pytest.raises(KeyError, match="1 of 2"):
        log_biomarkers_for([1, 99], out)
    with pytest.raises(ValueError, match="outcome-like"):
        read_csf_biomarkers(path, ["ttau", "event"])
    frame.loc[1, "ttau"] = 0.0
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="non-positive"):
        read_csf_biomarkers(path)
    assert all(is_outcome_column(c) for c in _OUTCOME_COLUMNS)
    assert not any(is_outcome_column(c) for c in (ID_COLUMN, *BIOMARKER_COLUMNS))


# -----------------------------------------------------------------------------
# The script never reads the outcome.
# -----------------------------------------------------------------------------


def _synthetic_project(root: Path, n_reference: int) -> DictConfig:
    """Files of a small project (339 patients, 30 proteins) and its config."""
    rng = np.random.default_rng(7)
    n, p, k = EXPECTED_COHORT_N, 30, 6
    rids = np.sort(rng.choice(np.arange(700_000, 800_000), size=n, replace=False))
    rid_index = pd.Index(rids.astype(np.int64), name="RID")
    plates = np.array([f"P{i:02d}" for i in range(6)])[rng.integers(0, 6, size=n)]
    factor = rng.normal(size=n)
    values = (
        10.0
        + np.outer(factor, rng.uniform(0.5, 1.2, size=p))
        + 0.3 * pd.Series(plates).factorize()[0][:, None]
        + rng.normal(size=(n, p))
    )
    values[rng.random(values.shape) < 0.02] = np.nan
    interim = root / "data" / "interim"
    processed = root / "data" / "processed"
    masks_dir = processed / "masks"
    for d in (interim, masks_dir):
        d.mkdir(parents=True)
    columns = pd.Index([f"S{j:04d}-1" for j in range(p)], name="SeqId")
    pd.DataFrame(values, index=rid_index, columns=columns).to_parquet(
        interim / "somascan_log2.parquet"
    )
    pd.DataFrame({"plate_id": plates}, index=rid_index).to_parquet(
        interim / "batch_metadata.parquet"
    )
    event = rng.integers(0, 2, size=n)
    covariates = pd.DataFrame(
        {
            ID_COLUMN: rids,
            "age": rng.normal(72, 7, size=n),
            "ttau": np.exp(5.5 + 0.3 * factor + 0.2 * rng.normal(size=n)),
            "ptau181": np.exp(3.0 + 0.3 * factor + 0.2 * rng.normal(size=n)),
            # Poison: outcome columns the diagnostic must never load.
            "event": event,
            "time_to_event_days": rng.integers(180, 3000, size=n),
            "converted": event.astype(bool),
            "DXCHANGE": rng.integers(1, 9, size=n),
        }
    )
    covariates.to_parquet(interim / "covariates_baseline.parquet")
    pd.DataFrame(
        {
            ID_COLUMN: rids,
            "event": event,
            "time_to_event_days": rng.integers(180, 3000, size=n),
        }
    ).to_parquet(interim / "cohort.parquet")

    strat = pd.DataFrame(
        {"event": event, "APOE4_carrier": rng.integers(0, 2, size=n)},
        index=rid_index,
    )
    splits = make_repeated_splits(strat, _SEEDS, n_outer=5, n_inner=3)
    for rep, folds in splits.items():
        name = "cv_splits.pkl" if rep == 1 else f"cv_splits_rep{rep}.pkl"
        (processed / name).write_bytes(serialize_splits(folds))

    expert = np.zeros((p, k), dtype=bool)
    assigned = np.arange(24)
    for j in range(k):
        expert[rng.choice(assigned, size=6, replace=False), j] = True
    for row in assigned[expert[assigned].sum(axis=1) == 0]:
        expert[row, rng.integers(0, k)] = True
    np.save(masks_dir / "unassigned_rows.npy", np.arange(24, p))
    manifest = [
        {
            "file": "expert_tau1.npz",
            "sha256": save_mask_npz(masks_dir / "expert_tau1.npz", expert),
        }
    ]
    strata = degree_strata(protein_degrees(expert), 5)
    for s in range(1, n_reference + 1):
        perm = permute_mask_within_strata(expert, strata, np.random.default_rng(s))
        name = f"perm_s{s:04d}.npz"
        manifest.append({"file": name, "sha256": save_mask_npz(masks_dir / name, perm)})
    pd.DataFrame(manifest).to_csv(masks_dir / "manifest.csv", index=False)

    reports = root / "reports"
    return OmegaConf.create(
        {
            "seed": 42,
            "splits": {
                "n_outer": 5,
                "n_inner": 3,
                "strat": "event_x_apoe4_carrier",
                "repeated": {"seeds": list(_SEEDS), "sha256": None},
            },
            "data": {
                "outputs": {
                    "somascan_log2_parquet": str(interim / "somascan_log2.parquet"),
                    "batch_metadata_parquet": str(interim / "batch_metadata.parquet"),
                    "covariates_parquet": str(interim / "covariates_baseline.parquet"),
                    "cohort_parquet": str(interim / "cohort.parquet"),
                    "cv_splits_pkl": str(processed / "cv_splits.pkl"),
                    "cv_splits_rep_pkl": str(processed / "cv_splits_rep{rep}.pkl"),
                }
            },
            "dominant_axis": {
                "masks_dir": str(masks_dir),
                "expert_mask": "expert_tau1",
                "control_masks": [f"perm_s{s:04d}" for s in range(1, 6)],
                "pooled_label": "perm_pooled",
                "n_components": 5,
                "biomarkers": list(BIOMARKER_COLUMNS),
                "node_corr_threshold": 0.7,
                "figure_fold": {"rep": 1, "outer": 0},
                "reference": {
                    "rep": 1,
                    "outer": 0,
                    "prefix": "perm",
                    "n_masks": n_reference,
                    "n_coherence_masks": 5,
                    "group_size": 5,
                },
                "design": {
                    "rep": 1,
                    "outer": 0,
                    "var_pc": [0.186, 0.071, 0.049, 0.039, 0.033],
                    "abs_r_log_ttau": 0.62,
                    "abs_r_log_ptau181": 0.58,
                    "expert": {
                        "node_pc1": [0.31, 0.53, 0.71],
                        "node_pc1_frac_gt": 0.27,
                        "coherence": [0.19, 0.22, 0.25],
                    },
                    "permuted": {
                        "node_pc1": [0.44, 0.62, 0.74],
                        "node_pc1_frac_gt": 0.35,
                        "coherence": [0.19, 0.21, 0.23],
                    },
                },
                "n_workers": 1,
                "blas_threads_per_worker": 1,
                "max_folds": None,
                "table": str(reports / "tables" / "dominant_axis.csv"),
                "reference_table": str(reports / "tables" / "reference.csv"),
                "log": str(reports / "logs" / "dominant_axis.txt"),
                "figure": str(reports / "figures" / "stage3_dominant_axis_v1.pdf"),
            },
        }
    )


def test_dominant_axis_reads_no_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole script reads no event, time or conversion column.

    The synthetic covariates table carries outcome columns and a cohort file
    with event and time sits next to it. Every ``pandas.read_parquet`` /
    ``read_csv`` call of a full run (one worker, so all reads happen in this
    process) is recorded: the cohort file is never opened, the covariates
    table is read with ``RID`` and the two biomarkers only, and no frame that
    the run loads holds an outcome-like column.
    """
    cfg = _synthetic_project(tmp_path, n_reference=10)
    script = _load_script(monkeypatch)
    calls: list[dict[str, Any]] = []

    def spy(original: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
        def wrapper(path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
            frame = original(path, *args, **kwargs)
            calls.append(
                {
                    "path": Path(str(path)).resolve(),
                    "columns": kwargs.get("columns"),
                    "loaded": [str(c) for c in frame.columns]
                    + [str(n) for n in frame.index.names if n is not None],
                }
            )
            return frame

        return wrapper

    monkeypatch.setattr(pd, "read_parquet", spy(pd.read_parquet))
    monkeypatch.setattr(pd, "read_csv", spy(pd.read_csv))

    table = script.run(cfg)

    outputs = cfg.data.outputs
    read_paths = {c["path"] for c in calls}
    assert Path(outputs.cohort_parquet).resolve() not in read_paths
    cov = [c for c in calls if c["path"] == Path(outputs.covariates_parquet).resolve()]
    assert len(cov) == 1
    requested = cov[0]["columns"]
    assert requested is not None, "covariates read without an explicit column list"
    assert list(requested) == [ID_COLUMN, *BIOMARKER_COLUMNS]
    loaded_outcome = sorted(
        {col for c in calls for col in c["loaded"] if is_outcome_column(col)}
    )
    assert loaded_outcome == [], f"{len(loaded_outcome)} outcome-like columns loaded"
    # The inputs that were read are the fold pipeline's, the covariates and the
    # mask manifest; nothing else.
    expected = {
        Path(outputs.somascan_log2_parquet).resolve(),
        Path(outputs.batch_metadata_parquet).resolve(),
        Path(outputs.covariates_parquet).resolve(),
        (Path(cfg.dominant_axis.masks_dir) / "manifest.csv").resolve(),
    }
    assert read_paths == expected

    # The run itself: 25 folds × (expert + 5 controls + pooled), and outputs.
    assert len(table) == 25 * 7
    assert set(table["mask"]) == {"expert_tau1", "perm_pooled"} | {
        f"perm_s{s:04d}" for s in range(1, 6)
    }
    da = cfg.dominant_axis
    for key in ("table", "reference_table", "log", "figure"):
        assert Path(str(da[key])).exists(), key
    ref = pd.read_csv(str(da.reference_table))
    assert len(ref) == 1 + 10
    assert int(ref["coherence_q50"].notna().sum()) == 1 + 5
    # No RID in the log or the tables.
    log_text = Path(str(da.log)).read_text(encoding="utf-8")
    table_text = Path(str(da.table)).read_text(encoding="utf-8")
    rids = pd.read_parquet(outputs.batch_metadata_parquet).index.astype(str)
    leaked = [r for r in rids if r in log_text or r in table_text]
    assert leaked == [], f"{len(leaked)} RIDs written to the log or table"


# -----------------------------------------------------------------------------
# Real data (aggregate table only).
# -----------------------------------------------------------------------------


@pytest.mark.skipif(not _REAL_TABLE.exists(), reason="run 04b_dominant_axis.py first")
def test_real_dominant_axis_table() -> None:
    """Repetition 1, fold 0 of the real table reproduces the expected values.

    Checks the values that do not depend on which permuted masks are drawn
    (variance shares, |r| with tau and pTau181, the expert mask). The permuted
    quartiles are compared in the log against the 999-mask reference.
    """
    table = pd.read_csv(_REAL_TABLE)
    assert len(table) == 25 * 7
    assert table.groupby(["rep", "outer_fold"]).ngroups == 25
    fold = table[(table["rep"] == 1) & (table["outer_fold"] == 0)]
    expert = fold[fold["mask"] == "expert_tau1"].iloc[0]
    for k, design in enumerate((18.6, 7.1, 4.9, 3.9, 3.3), start=1):
        assert round(100 * expert[f"var_pc{k}"], 1) == design
    assert round(expert["abs_r_log_ttau"], 2) == 0.62
    assert round(expert["abs_r_log_ptau181"], 2) == 0.58
    assert [round(expert[f"node_pc1_q{q}"], 2) for q in (25, 50, 75)] == [
        0.31,
        0.53,
        0.71,
    ]
    assert round(expert["node_pc1_frac_gt"], 2) == 0.27
    assert [round(expert[f"coherence_q{q}"], 2) for q in (25, 50, 75)] == [
        0.19,
        0.22,
        0.25,
    ]
