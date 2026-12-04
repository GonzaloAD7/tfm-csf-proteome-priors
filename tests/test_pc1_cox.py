"""Tests of PC1 per pathway + Cox ridge (arm ``pc1_cox``).

Synthetic cohorts with the synthetic log2 proteome of ``tests/test_coxnet.py``
and small synthetic mask folders laid out like the real ones (boolean CSR files,
``unassigned_rows.npy`` and a ``manifest.csv`` with sha256), except the last
test, which reads the written fold table and skips when it is absent.
Assertion messages give counts and aggregates, never RIDs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal
from scipy import sparse
from sklearn.decomposition import PCA

from tests.test_coxnet import _data, _load_script, _splits, _synthetic_project
from tests.test_nested_cv import _options, _scrambled, _store
from tests.test_pca_cox import _train_fold
from tfm.data.masks import save_mask_npz, sha256_file
from tfm.evaluation.statistical import corrected_resampled_t, randomization_p
from tfm.models.baselines import (
    COX_RIDGE_ALPHAS,
    COX_RIDGE_SOLVER,
    PC1_DENSE_COMPONENTS,
    PathwayPC1Cox,
    PathwayPC1CoxArm,
    Pc1CoxSettings,
    fit_cox_ridge,
    fit_pathway_pc1,
    node_pc1,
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

_ROOT = Path(__file__).resolve().parents[1]
#: A small grid keeps the synthetic runs fast (inner train folds of ~50).
_SETTINGS = Pc1CoxSettings(alphas=(0.1, 1.0, 10.0, 100.0), n_dense=4)
_SURV_TIMES: tuple[float, ...] = (365.0, 730.0, 1095.0)
_FOLD_TABLE = _ROOT / "reports" / "tables" / "folds" / "pc1_cox.csv"


def _write_masks(
    folder: Path, n_rows: int, n_dense: int, n_perm: int = 3, seed: int = 11
) -> np.ndarray:
    """A mask folder like the real one: ``expert_tau1`` with 10 overlapping nodes over
    the first ``n_rows - n_dense`` proteins, ``perm_s0001``… (rows permuted
    among the assigned proteins: node sizes kept), ``perm_s{n_perm + 1}`` an
    exact copy of the expert mask, the dense block in ``unassigned_rows.npy``
    and ``manifest.csv``. Returns the expert mask (dense bool)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    assigned = n_rows - n_dense
    n_nodes = 10
    mask = np.zeros((n_rows, n_nodes), dtype=bool)
    for row in range(assigned):
        mask[row, row % n_nodes] = True
    for j in range(n_nodes):  # overlaps
        mask[rng.choice(assigned, size=3, replace=False), j] = True
    masks = {"expert_tau1": mask}
    for k in range(1, n_perm + 1):
        order = np.arange(n_rows)
        order[:assigned] = rng.permutation(assigned)
        masks[f"perm_s{k:04d}"] = mask[order]
    masks[f"perm_s{n_perm + 1:04d}"] = mask.copy()
    rows = []
    for name, matrix in masks.items():
        digest = save_mask_npz(folder / f"{name}.npz", sparse.csr_matrix(matrix))
        rows.append({"file": f"{name}.npz", "kind": "mask", "sha256": digest})
    np.save(folder / "unassigned_rows.npy", np.arange(assigned, n_rows))
    rows.append(
        {
            "file": "unassigned_rows.npy",
            "kind": "unassigned_rows",
            "sha256": sha256_file(folder / "unassigned_rows.npy"),
        }
    )
    pd.DataFrame(rows).to_csv(folder / "manifest.csv", index=False)
    return mask


def _run(
    tmp: Path,
    data: CohortData,
    splits: dict[int, Any],
    masks_dir: Path,
    mask_ids: Any,
    **kwargs: Any,
) -> PredictionStore:
    store = _store(tmp)
    run_nested_cv(
        PathwayPC1CoxArm(masks_dir, _SETTINGS),
        splits,
        [1],
        data=data,
        store=store,
        options=_options(survival_times=_SURV_TIMES),
        mask_ids=mask_ids,
        **kwargs,
    )
    return store


# -----------------------------------------------------------------------------
# Settings, sign rule and the transform.
# -----------------------------------------------------------------------------


def test_pc1_cox_settings_and_config(tmp_path: Path) -> None:
    """The design's settings by default; the config identifies the arm, the
    solver and the mask set; the arm and its bound form follow the protocol."""
    default = Pc1CoxSettings()
    assert default.alphas == COX_RIDGE_ALPHAS and len(default.alphas) == 12
    assert default.n_dense == PC1_DENSE_COMPONENTS == 16
    assert (
        Pc1CoxSettings.from_config({"n_dense": 16}, list(COX_RIDGE_ALPHAS)) == default
    )
    for bad in (
        {"alphas": ()},
        {"alphas": (0.0,)},
        {"alphas": (1.0, 1.0)},
        {"n_dense": 0},
    ):
        with pytest.raises(ValueError):
            Pc1CoxSettings(**bad)
    masks_dir = tmp_path / "masks"
    _write_masks(masks_dir, 150, 30)
    arm = PathwayPC1CoxArm(masks_dir, _SETTINGS)
    assert isinstance(arm, Arm) and arm.name == "pc1_cox" and arm.uses_proteomics
    assert arm.config["cox_solver"] == COX_RIDGE_SOLVER
    assert arm.config["masks_manifest_sha256"] == sha256_file(
        masks_dir / "manifest.csv"
    )
    json.dumps(arm.config)
    bound = arm.for_mask("perm_s0001")
    assert isinstance(bound, Arm) and isinstance(bound, PathwayPC1Cox)
    assert bound.config == arm.config and bound.name == arm.name
    with pytest.raises(RuntimeError, match="needs a mask"):
        arm.fit(None, {}, -1)  # type: ignore[arg-type]


def test_pathway_pc1_sign_invariant() -> None:
    """The node direction does not depend on the sign LAPACK returns: a block
    and its negation give the same loadings (summing positive); when the sum
    is ~0 the largest loading is made positive; the share is s1² / Σ s²."""
    rng = np.random.default_rng(1)
    # Fewer proteins than patients (Gram XᵀX) and more (XXᵀ mapped back).
    for shape in ((60, 7), (30, 50)):
        block = rng.normal(size=shape) @ rng.normal(size=(shape[1], shape[1]))
        v, share = node_pc1(block)
        v_neg, share_neg = node_pc1(-block)
        np.testing.assert_allclose(v, v_neg, atol=1e-12)
        assert v.sum() > 0 and share == pytest.approx(share_neg)
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-12)
        _, singular, vt = np.linalg.svd(block, full_matrices=False)
        assert share == pytest.approx(singular[0] ** 2 / np.sum(singular**2), rel=1e-10)
        np.testing.assert_allclose(v, vt[0] * np.sign(vt[0].sum()), atol=1e-10)
    a = rng.normal(size=60)
    tied = np.column_stack([a, -a])  # PC1 = (1, -1)/sqrt(2): its loadings sum to 0
    for x in (tied, -tied):
        w, _ = node_pc1(x)
        assert abs(w.sum()) < 1e-12 and w[0] > 0
    with pytest.raises(ValueError):
        node_pc1(np.zeros((5, 0)))


def test_pathway_pc1_uses_train_only(tmp_path: Path) -> None:
    """Every node's PC1 and the dense PCs are those of the train matrix alone
    (not of train and test), and the test fold reaches nothing fitted:
    changing its proteome or labels leaves the params, the fit artifacts and
    the inner predictions unchanged; only a changed proteome moves its risks."""
    masks_dir = tmp_path / "masks"
    mask = _write_masks(masks_dir, 150, 30)
    data, cohort = _data()
    splits = _splits(cohort)
    train, m = _train_fold(data, splits)
    transform = fit_pathway_pc1(m.X_train, mask, np.arange(120, 150), 4)
    x = m.X_train.to_numpy(np.float64)
    both = np.vstack([x, m.X_test.to_numpy(np.float64)])
    loadings = transform.loadings.toarray()
    moved = 0
    for j in range(mask.shape[1]):
        rows = np.flatnonzero(mask[:, j])
        expected, _ = node_pc1(x[:, rows])
        np.testing.assert_allclose(loadings[rows, j], expected, atol=1e-12)
        assert np.all(loadings[~mask[:, j], j] == 0.0)
        pooled, _ = node_pc1(both[:, rows])
        moved += int(abs(float(pooled @ expected)) < 1.0 - 1e-6)
    assert moved > 0  # a PC1 that had seen the test rows would differ
    reference = PCA(n_components=4, svd_solver="full").fit(x[:, 120:])
    np.testing.assert_allclose(transform.dense.mean, reference.mean_, atol=1e-12)
    np.testing.assert_allclose(
        np.abs(transform.dense.components), np.abs(reference.components_), atol=1e-10
    )

    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for label in ("base", "proteome", "labels"):
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        store = _run(
            tmp_path / label,
            variant,
            splits,
            masks_dir,
            ["expert_tau1", "perm_s0001"],
            outer_folds=[0],
        )
        runs[label] = {
            "pred": read_predictions(store, "pc1_cox"),
            "inner": read_inner_predictions(store, "pc1_cox"),
            "table": read_fold_table(store, "pc1_cox"),
            "fit": pd.read_parquet(store.artifact_path("pc1_cox", "fit")),
            "coef": pd.read_parquet(store.artifact_path("pc1_cox", "coef")),
        }
    base = runs["base"]
    for label in ("proteome", "labels"):
        changed = runs[label]
        assert changed["table"]["params"].tolist() == base["table"]["params"].tolist()
        assert_frame_equal(changed["inner"], base["inner"])
        assert_frame_equal(changed["fit"], base["fit"])
        assert_frame_equal(changed["coef"], base["coef"])
    assert_frame_equal(runs["labels"]["pred"], base["pred"])
    assert not np.allclose(runs["proteome"]["pred"]["risk"], base["pred"]["risk"])


def test_identical_masks_identical_predictions(tmp_path: Path) -> None:
    """Two masks with the same content give bit-identical choices, predictions
    and inner predictions (the arm depends on the mask, not on its name);
    a permuted mask gives others. Only the expert mask stores coefficients."""
    masks_dir = tmp_path / "masks"
    _write_masks(masks_dir, 150, 30, n_perm=3)
    data, cohort = _data()
    splits = _splits(cohort)
    masks = ["expert_tau1", "perm_s0001", "perm_s0004"]  # perm_s0004 = expert copy
    store = _run(tmp_path / "run", data, splits, masks_dir, masks)
    pred = read_predictions(store, "pc1_cox").set_index(["outer_fold", "RID", "seed"])
    inner = read_inner_predictions(store, "pc1_cox").set_index(
        ["outer_fold", "inner_fold", "RID", "seed"]
    )
    table = read_fold_table(store, "pc1_cox").set_index(["outer_fold", "mask_id"])
    by = {m: pred[pred["mask_id"] == m]["risk"] for m in masks}
    np.testing.assert_array_equal(
        by["expert_tau1"].to_numpy(), by["perm_s0004"].to_numpy()
    )
    assert not np.allclose(by["expert_tau1"].to_numpy(), by["perm_s0001"].to_numpy())
    inner_by = {m: inner[inner["mask_id"] == m]["risk"] for m in masks}
    np.testing.assert_array_equal(
        inner_by["expert_tau1"].to_numpy(), inner_by["perm_s0004"].to_numpy()
    )
    for fold in range(3):
        assert (
            table.loc[(fold, "expert_tau1"), "params"]
            == table.loc[(fold, "perm_s0004"), "params"]
        )
        assert (
            table.loc[(fold, "expert_tau1"), "c_harrell"]
            == table.loc[(fold, "perm_s0004"), "c_harrell"]
        )
    coef = pd.read_parquet(store.artifact_path("pc1_cox", "coef"))
    assert set(coef["mask_id"]) == {"expert_tau1"}
    assert len(coef) == 3 * (10 + 4)  # 3 folds × (10 nodes + 4 dense PCs)
    fit = pd.read_parquet(store.artifact_path("pc1_cox", "fit"))
    assert len(fit) == 3 * len(masks)
    assert (fit[["warn_convergence", "warn_all_zero", "warn_other"]] == 0).all().all()
    surv = pred[[c for c in pred.columns if c.startswith("surv_")]].to_numpy()
    assert np.isfinite(surv).all() and (surv >= 0).all() and (surv <= 1).all()
    assert np.all(np.diff(surv, axis=1) <= 1e-12)


def test_pc1_cox_matches_manual_fold(tmp_path: Path) -> None:
    """On outer fold 0, the stored test risks of the expert mask are those of
    the node PC1s and dense PCs fitted by hand on the fold pipeline's train
    matrix and the Cox ridge at the stored α."""
    masks_dir = tmp_path / "masks"
    mask = _write_masks(masks_dir, 150, 30)
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(
        tmp_path / "run", data, splits, masks_dir, ["expert_tau1"], outer_folds=[0]
    )
    params = json.loads(read_fold_table(store, "pc1_cox")["params"].iloc[0])
    assert _SETTINGS.alphas[params["alpha_index"]] == params["alpha"]
    assert len(params["inner_c"]) == len(_SETTINGS.alphas)
    stored = read_predictions(store, "pc1_cox").set_index("RID")["risk"]
    train, m = _train_fold(data, splits)
    x = m.X_train.to_numpy(np.float64)
    x_test = m.X_test.to_numpy(np.float64)
    node_scores = np.zeros((x.shape[0], 10))
    node_test = np.zeros((x_test.shape[0], 10))
    for j in range(10):
        rows = np.flatnonzero(mask[:, j])
        v, _ = node_pc1(x[:, rows])
        node_scores[:, j] = x[:, rows] @ v
        node_test[:, j] = x_test[:, rows] @ v
    dense = PCA(n_components=4, svd_solver="full").fit(x[:, 120:])
    z = np.hstack([node_scores, dense.transform(x[:, 120:])])
    z_test = np.hstack([node_test, dense.transform(x_test[:, 120:])])
    assert train.event is not None and train.time is not None
    head = fit_cox_ridge(z, train.event, train.time, float(params["alpha"]))
    expected = head.linear_predictor(z_test)
    got = stored.loc[list(m.X_test.index)].to_numpy()
    np.testing.assert_allclose(got, expected, atol=1e-8)


def test_for_mask_checks_files(tmp_path: Path) -> None:
    """A tampered mask, a mask missing from the manifest, a tampered dense
    block and a mask whose empty rows are not the dense block are refused."""
    masks_dir = tmp_path / "masks"
    mask = _write_masks(masks_dir, 150, 30)
    arm = PathwayPC1CoxArm(masks_dir, _SETTINGS)
    with pytest.raises(ValueError, match="not in the mask manifest"):
        save_mask_npz(masks_dir / "perm_s0999.npz", sparse.csr_matrix(mask))
        arm.for_mask("perm_s0999")
    with pytest.raises(FileNotFoundError):
        arm.for_mask("perm_s0998")
    other = mask.copy()
    other[0, :] = False  # an assigned protein left without a node
    manifest = pd.read_csv(masks_dir / "manifest.csv")
    digest = save_mask_npz(masks_dir / "odd.npz", sparse.csr_matrix(other))
    manifest = pd.concat(
        [
            manifest,
            pd.DataFrame([{"file": "odd.npz", "kind": "mask", "sha256": digest}]),
        ]
    )
    manifest.to_csv(masks_dir / "manifest.csv", index=False)
    with pytest.raises(ValueError, match="empty rows"):
        PathwayPC1CoxArm(masks_dir, _SETTINGS).for_mask("odd")
    path = masks_dir / "perm_s0001.npz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        PathwayPC1CoxArm(masks_dir, _SETTINGS).for_mask("perm_s0001")
    np.save(masks_dir / "unassigned_rows.npy", np.arange(121, 150))
    with pytest.raises(ValueError, match="sha256"):
        PathwayPC1CoxArm(masks_dir, _SETTINGS)
    with pytest.raises(ValueError, match="belongs to a node"):
        fit_pathway_pc1(pd.DataFrame(np.zeros((5, 150))), mask, [0, 1], 1)


# -----------------------------------------------------------------------------
# The script (synthetic project) and the H1 quantities.
# -----------------------------------------------------------------------------


def _pc1_project(root: Path, gate_open: bool) -> tuple[DictConfig, Path, pd.Series]:
    cfg, base_yaml, rids = _synthetic_project(root, gate_open)
    masks_dir = root / "data" / "processed" / "masks"
    _write_masks(masks_dir, 80, 20, n_perm=4)
    cfg.baseline.model = "pc1_cox"
    cfg.baseline.ridge_alphas = [0.1, 1.0, 10.0, 100.0]
    cfg.baseline.pc1_cox = OmegaConf.create(
        {
            "masks_dir": str(masks_dir),
            "expert": "expert_tau1",
            "n_dense": 3,
            "n_permutations_rep1": 4,
            "n_permutations": 2,
            "resume": False,
        }
    )
    cfg.baseline.outputs.pc1_cox_h1_table = str(
        root / "reports" / "tables" / "pc1_cox_h1.csv"
    )
    return cfg, base_yaml, rids


def test_train_baselines_script_pc1_cox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script refuses to run before G0 (reading no mask, writing nothing),
    then runs the arm on the expert mask and its permutations, stores d-bar
    and the randomization p (recomputed here from the fold table), and logs
    aggregates only."""
    script = _load_script(monkeypatch)
    closed_cfg, closed_base, _ = _pc1_project(tmp_path / "closed", False)
    with pytest.raises(G0NotPassedError):
        script.run_pc1_cox_arm(closed_cfg, base_yaml=closed_base)
    assert not (tmp_path / "closed" / "data" / "processed" / "predictions").exists()
    assert not (tmp_path / "closed" / "reports").exists()

    cfg, base_yaml, rids = _pc1_project(tmp_path / "open", True)
    script.run_pc1_cox_arm(cfg, base_yaml=base_yaml)
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    table = read_fold_table(store, "pc1_cox")
    reps = [int(r) for r in cfg.baseline.reps]
    expected_rows = sum(5 * (1 + (4 if r == 1 else 2)) for r in reps)
    assert len(table) == expected_rows and table["c_harrell"].notna().all()

    h1 = pd.read_csv(cfg.baseline.outputs.pc1_cox_h1_table)
    assert list(h1.columns) == list(script.PC1_H1_COLUMNS) and len(h1) == 1
    keys = ["rep", "outer_fold"]
    expert = table[table["mask_id"] == "expert_tau1"].set_index(keys).sort_index()
    controls = table[table["mask_id"].isin(["perm_s0001", "perm_s0002"])]
    d = expert["c_harrell"] - controls.groupby(keys)["c_harrell"].mean()
    ct = corrected_resampled_t(
        d.to_numpy(), expert["n_train"].mean(), expert["n_test"].mean()
    )
    assert h1["d_bar"].iloc[0] == pytest.approx(ct.estimate, abs=1e-12)
    assert h1["ci95_low"].iloc[0] == pytest.approx(ct.ci95[0], abs=1e-12)
    rep1 = table[table["rep"] == 1].groupby("mask_id")[["n_concordant", "n_comparable"]]
    cw = rep1.sum()["n_concordant"] / rep1.sum()["n_comparable"]
    p = randomization_p(float(cw["expert_tau1"]), cw.drop("expert_tau1").to_numpy())
    assert h1["p_randomization"].iloc[0] == pytest.approx(p)
    assert h1["n_randomization_masks"].iloc[0] == 4

    log_path = Path(str(cfg.baseline.outputs.arm_log).format(arm="pc1_cox"))
    log = log_path.read_text(encoding="utf-8")
    assert "H1 quantities" in log and "randomization, repetition 1" in log
    assert "Node coherence" in log and "Newton solver" in log
    assert "G0 passed" in log
    assert "mask perm_s0001 " not in log  # runner lines: the expert mask only
    tokens_rids = {str(int(r)) for r in rids}
    for path in (log_path, store.fold_table_path("pc1_cox")):
        text = path.read_text(encoding="utf-8")
        assert not text.count("\r"), path.name
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not tokens_rids & tokens, f"{path.name} contains patient identifiers"


#: The ``nopc1`` variant of ``configs/train_baselines.yaml`` (Δ_bio⊥), with
#: the same keys; the synthetic project keeps its own mask counts.
_NOPC1 = {
    "description": "test: train-fold PC1 removed, repetition 1",
    "arms": ["pc1_cox"],
    "remove_pc1": True,
    "overrides": {
        "baseline": {"reps": [1]},
        "nested_cv": {"store_inner_predictions": False},
    },
}


def _sha256s(paths: list[Path]) -> dict[str, str]:
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def test_train_baselines_script_pc1_cox_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``baseline.variant=nopc1`` (Δ_bio⊥): refused before G0
    (nothing read or written); then a store ``pc1_cox__nopc1`` with
    ``remove_pc1: true`` in its identity, repetition 1 only although the
    config lists two, the expert mask and its permutations, no inner
    predictions, its own log and H1 table, PC1-removed matrices in the fold
    cache (repetition 1 only), predictions that differ from the main
    analysis's; every file of the main analysis byte-identical. Another model
    refuses a variant."""
    script = _load_script(monkeypatch)
    closed, closed_base, _ = _pc1_project(tmp_path / "closed", False)
    closed.baseline.variants = {"nopc1": _NOPC1}
    closed.baseline.variant = "nopc1"
    with pytest.raises(G0NotPassedError):
        script.run_pc1_cox_arm(closed, base_yaml=closed_base)
    for path in ("data/processed/predictions", "data/interim/folds", "reports"):
        assert not (tmp_path / "closed" / path).exists(), path

    root = tmp_path / "open"
    cfg, base_yaml, rids = _pc1_project(root, True)
    cfg.baseline.variants = {"nopc1": _NOPC1}
    cfg.baseline.variant = None
    script.run_pc1_cox_arm(cfg, base_yaml=base_yaml)  # the main analysis
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    log_of = str(cfg.baseline.outputs.arm_log)
    h1_main = Path(str(cfg.baseline.outputs.pc1_cox_h1_table))
    main_files = [
        store.predictions_path("pc1_cox"),
        store.inner_path("pc1_cox"),
        store.fold_table_path("pc1_cox"),
        store.meta_path("pc1_cox"),
        store.artifact_path("pc1_cox", "fit"),
        store.artifact_path("pc1_cox", "coef"),
        h1_main,
        Path(log_of.format(arm="pc1_cox")),
    ]
    before = _sha256s(main_files)

    cfg.baseline.reps = [1, 2]  # the variant runs repetition 1 only
    cfg.baseline.variant = "nopc1"
    script.run_pc1_cox_arm(cfg, base_yaml=base_yaml)
    name = "pc1_cox__nopc1"
    assert _sha256s(main_files) == before
    main_meta = json.loads(store.meta_path("pc1_cox").read_text(encoding="utf-8"))
    meta = json.loads(store.meta_path(name).read_text(encoding="utf-8"))
    assert main_meta["identity"]["remove_pc1"] is False
    assert meta["store_name"] == name and meta["identity"]["remove_pc1"] is True
    for key in ("data_fingerprint", "uno_tau_days", "base_seed", "runner_version"):
        assert meta["identity"][key] == main_meta["identity"][key], key
    assert sorted(meta["files"]) == [
        "artifact:coef",
        "artifact:fit",
        "fold_table",
        "predictions",
    ]
    assert not store.inner_path(name).exists()

    table = read_fold_table(store, name)
    masks = ["expert_tau1"] + [f"perm_s{k:04d}" for k in range(1, 5)]
    assert set(table["rep"]) == {1} and len(table) == 5 * len(masks)
    assert sorted(table["mask_id"].unique()) == sorted(masks)
    assert table["c_harrell"].notna().all()
    predictions = read_predictions(store, name)
    assert set(predictions["rep"]) == {1}
    main_predictions = read_predictions(store, "pc1_cox")
    main_risk, risk = (
        frame[frame["mask_id"] == "expert_tau1"].set_index("RID")["risk"]
        for frame in (main_predictions, predictions)
    )
    main_risk, risk = main_risk.align(risk)
    assert not np.allclose(main_risk.to_numpy(), risk.to_numpy())

    h1 = pd.read_csv(h1_main.with_name(f"{name}_h1.csv"))
    keys = ["rep", "outer_fold"]
    expert = table[table["mask_id"] == "expert_tau1"].set_index(keys).sort_index()
    controls = table[table["mask_id"].isin(["perm_s0001", "perm_s0002"])]
    d = expert["c_harrell"] - controls.groupby(keys)["c_harrell"].mean()
    assert len(d) == 5  # J = 5: repetition 1 only
    ct = corrected_resampled_t(
        d.to_numpy(), expert["n_train"].mean(), expert["n_test"].mean()
    )
    assert h1["d_bar"].iloc[0] == pytest.approx(ct.estimate, abs=1e-12)
    sums = table.groupby("mask_id")[["n_concordant", "n_comparable"]].sum()
    cw = sums["n_concordant"] / sums["n_comparable"]
    p = randomization_p(float(cw["expert_tau1"]), cw.drop("expert_tau1").to_numpy())
    assert h1["p_randomization"].iloc[0] == pytest.approx(p)
    assert h1["n_randomization_masks"].iloc[0] == 4

    cache = Path(cfg.data.outputs.fold_cache_dir)
    nopc1 = sorted(cache.rglob("zscore_nopc1_meta.json"))
    assert len(nopc1) == 5 * 4  # 5 outer and 15 inner folds
    assert all(p.relative_to(cache).parts[0] == "rep1" for p in nopc1)
    for path in nopc1:
        fold_meta = json.loads(path.read_text(encoding="utf-8"))
        assert fold_meta["remove_pc1"] is True and fold_meta["audit"]["pc1_removed"]

    log = Path(log_of.format(arm=name)).read_text(encoding="utf-8")
    assert "variant 'nopc1' (store 'pc1_cox__nopc1')" in log
    assert "remove_pc1     : True" in log and "G0 passed" in log
    assert "then the train-fold PC1 removed and not re-standardized" in log
    assert f"stored in {name}_h1.csv" in log
    tokens_rids = {str(int(r)) for r in rids}
    for path in (Path(log_of.format(arm=name)), store.fold_table_path(name)):
        text = path.read_text(encoding="utf-8")
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not tokens_rids & tokens, f"{path.name} contains patient identifiers"

    # A model without variants refuses one before running anything.
    other = cfg.copy()
    other.baseline.model = "coxnet"
    with pytest.raises(ValueError, match="defined only for"):
        script.main(other)
    assert not store.meta_path("coxnet").exists()


# -----------------------------------------------------------------------------
# Real run (skipped without the written outputs; aggregates only).
# -----------------------------------------------------------------------------


def test_real_pc1_cox_outputs() -> None:
    """The written fold table: the expert mask and 999 permuted
    masks in repetition 1, the expert mask and 30 in repetitions 2–5, every
    metric estimable, a valid α per mask and fold; the H1 table is there."""
    if not _FOLD_TABLE.exists():
        pytest.skip("pc1_cox fold table not present.")
    store = PredictionStore(
        _ROOT / "data" / "processed" / "predictions", _FOLD_TABLE.parent
    )
    table = read_fold_table(store, "pc1_cox")
    masks = table.groupby("rep")["mask_id"].nunique()
    assert masks.loc[1] == 1000
    assert (masks.drop(index=1) == 31).all()
    assert len(table) == 5 * 1000 + 4 * 5 * 31
    assert table[["c_harrell", "uno_c", "auc_24", "auc_36"]].notna().all().all()
    for raw in table["params"]:
        params = json.loads(raw)
        assert COX_RIDGE_ALPHAS[params["alpha_index"]] == params["alpha"]
    assert (_ROOT / "reports" / "tables" / "pc1_cox_h1.csv").exists()
