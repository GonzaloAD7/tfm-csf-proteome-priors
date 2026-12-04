"""Tests for the outcome-free mask figure and method diagrams.

The panel data of ``stage3_masks`` come from the pure functions of
:mod:`tfm.data.mask_description`, checked here on small synthetic masks.
``test_mask_figures_read_no_outcome`` runs both figure scripts
(``04d_mask_figures.py`` and ``04e_method_diagrams.py``) on a synthetic
project whose interim folder holds outcome files, and checks that neither
script opens them (as the dominant-axis test does).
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

from tfm.data.mask_description import (
    control_summary,
    degree_histogram,
    kept_fractions,
    pair_jaccards,
    strata_table,
    summary_row,
)
from tfm.data.masks import (
    curveball_randomize,
    degree_strata,
    jaccard_matrix,
    permute_mask_within_strata,
    protein_degrees,
    save_mask_npz,
)
from tfm.data.pathways import UNASSIGNED_NODE_ID

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = {
    "masks": _ROOT / "scripts" / "04d_mask_figures.py",
    "diagrams": _ROOT / "scripts" / "04e_method_diagrams.py",
}


def _mask(seed: int = 0, p: int = 40, k: int = 8, n_assigned: int = 30) -> np.ndarray:
    """Synthetic expert mask: rows >= n_assigned are the dense block."""
    rng = np.random.default_rng(seed)
    m = np.zeros((p, k), dtype=bool)
    for j in range(k):
        m[rng.choice(n_assigned, size=int(rng.integers(5, 12)), replace=False), j] = (
            True
        )
    for row in np.flatnonzero(m[:n_assigned].sum(axis=1) == 0):
        m[row, rng.integers(0, k)] = True
    return m


def _load_script(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_script", _SCRIPTS[name])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------------------------
# Pure functions.
# -----------------------------------------------------------------------------


def test_degree_histogram_and_strata() -> None:
    m = np.array(
        [[1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool
    )
    hist = degree_histogram(sp.csr_matrix(m))
    assert hist.to_dict("list") == {"degree": [1, 2, 3], "n_proteins": [3, 1, 1]}
    strata = strata_table(m, 2)
    # Degrees 1 (3 proteins) close a stratum; 2 and 3 (1 each) form the last.
    assert strata.to_dict("list") == {
        "stratum": [1, 2],
        "degree_min": [1, 2],
        "degree_max": [1, 3],
        "n_proteins": [3, 2],
    }
    # The same partition as the function that built the masks.
    built = degree_strata(protein_degrees(m), 2)
    assert [len(s) for s in built] == strata["n_proteins"].tolist()
    assert len(strata_table(m, None)) == 1
    assert len(strata_table(m, 1)) == 3


def test_kept_fractions() -> None:
    m = _mask()
    shifted = np.roll(m, 1, axis=1)
    got = kept_fractions(m, [m, shifted])
    assert got[0] == pytest.approx(1.0)
    assert got[1] == pytest.approx(float((m & shifted).sum() / m.sum()))
    with pytest.raises(ValueError, match="Shape"):
        kept_fractions(m, [m[:, :-1]])
    with pytest.raises(ValueError, match="no connection"):
        kept_fractions(np.zeros_like(m), [m])


def test_pair_jaccards_permutation_keeps_curveball_breaks() -> None:
    m = _mask(seed=3)
    strata = degree_strata(protein_degrees(m), 5)
    perm = permute_mask_within_strata(m, strata, np.random.default_rng(1))
    x, y = pair_jaccards(m, perm, threshold=0.05)
    assert x.size > 0
    np.testing.assert_allclose(y, x)  # MᵀM preserved, so every Jaccard is
    jac = jaccard_matrix(m)
    assert x.size == int(np.triu(jac > 0.05, k=1).sum())
    cb, _ = curveball_randomize(m, np.random.default_rng(2), n_steps=2000)
    _, y_cb = pair_jaccards(m, cb, threshold=0.05)
    assert not np.allclose(y_cb, x)


def test_control_summary_and_summary_row() -> None:
    m = _mask(seed=5)
    strata = degree_strata(protein_degrees(m), 5)
    controls = {
        f"perm_s{s:04d}": permute_mask_within_strata(
            m, strata, np.random.default_rng(s)
        )
        for s in (1, 2, 3)
    }
    row, frac = control_summary("perm", m, controls, 0.05, len(strata))
    assert row["n_masks"] == 3 and row["n_gram_equal"] == 3
    assert row["n_strata"] == len(strata)
    np.testing.assert_allclose(frac, kept_fractions(m, controls.values()))
    assert row["frac_kept_mean"] == pytest.approx(float(frac.mean()))
    assert row["pairs_max_jaccard"] <= 1.0
    s = summary_row("expert", m, 0.05)
    assert s["K"] == m.shape[1] and s["nnz"] == m.sum()
    assert s["covered_proteins"] == 30
    assert s["n_nodes_lt5"] == 0


# -----------------------------------------------------------------------------
# The scripts read no outcome.
# -----------------------------------------------------------------------------


def _synthetic_project(root: Path) -> tuple[DictConfig, DictConfig, set[Path]]:
    """Masks, pathway mask, fold audit and poison outcome files; both configs."""
    rng = np.random.default_rng(11)
    p, k, n_assigned = 40, 8, 30
    interim = root / "data" / "interim"
    processed = root / "data" / "processed"
    masks_dir = processed / "masks"
    for d in (interim, masks_dir, root / "reports" / "tables"):
        d.mkdir(parents=True, exist_ok=True)

    expert = _mask(seed=11, p=p, k=k, n_assigned=n_assigned)
    variant = expert[:, :6]
    manifest: list[dict[str, Any]] = []

    def save(name: str, kind: str, mask: np.ndarray, seed: float = np.nan) -> None:
        sha = save_mask_npz(masks_dir / f"{name}.npz", mask)
        manifest.append(
            {
                "file": f"{name}.npz",
                "kind": kind,
                "seed": seed,
                "K": mask.shape[1],
                "nnz": int(mask.sum()),
                "sha256": sha,
            }
        )

    save("expert_tau1", "expert", expert)
    save("expert_tau08", "expert_expl", variant)
    for kind, min_size in (("perm", 5), ("perm_strict", 1), ("perm_uniform", None)):
        strata = degree_strata(protein_degrees(expert), min_size)
        for s in (1, 2):
            mask = permute_mask_within_strata(expert, strata, np.random.default_rng(s))
            save(f"{kind}_s{s:04d}", kind, mask, float(s))
    for s in (1, 2):
        cb, _ = curveball_randomize(expert, np.random.default_rng(s), n_steps=500)
        save(f"curveball_s{s:04d}", "curveball", cb, float(s))
    nodes = pd.DataFrame(
        {
            "pathway_id": [f"P{j}" for j in range(k)],
            "name": [f"pathway {j}" for j in range(k)],
            "source_db": ["KEGG"] * 5 + ["Reactome"] * 3,
            "size": expert.sum(axis=0),
            "aliases": [""] * k,
        }
    )
    nodes_path = masks_dir / "expert_tau1_nodes.parquet"
    nodes.to_parquet(nodes_path)
    np.save(masks_dir / "unassigned_rows.npy", np.arange(n_assigned, p))
    from tfm.data.masks import sha256_file

    for file in ("expert_tau1_nodes.parquet", "unassigned_rows.npy"):
        manifest.append(
            {
                "file": file,
                "kind": "nodes" if file.endswith("parquet") else "unassigned_rows",
                "seed": np.nan,
                "K": np.nan,
                "nnz": np.nan,
                "sha256": sha256_file(masks_dir / file),
            }
        )
    pd.DataFrame(manifest).to_csv(masks_dir / "manifest.csv", index=False)

    # Pathway mask before dedup: the expert nodes, 3 nested copies, unassigned.
    extra = expert[:, :3] & (rng.random((p, 3)) < 0.8)
    unassigned_col = np.zeros((p, 1), dtype=bool)
    unassigned_col[n_assigned:, 0] = True
    full = np.hstack([expert, extra, unassigned_col]).astype(np.int8)
    sp.save_npz(processed / "pathway_mask.npz", sp.csr_matrix(full))
    meta_index = [f"P{j}" for j in range(k + 3)] + [UNASSIGNED_NODE_ID]
    pd.DataFrame(
        {"name": meta_index, "source_db": "x", "size_in_mask": full.sum(axis=0)},
        index=pd.Index(meta_index, name="pathway_id"),
    ).to_parquet(processed / "pathway_meta.parquet")

    logs = root / "reports" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "masks_audit.txt").write_text(
        "  perm: 2 masks, strata 3\n    frac kept             0.5000 (sd 0.1)\n",
        encoding="utf-8",
    )
    audit = pd.DataFrame(
        {
            "level": ["outer"] * 5 + ["inner"] * 3,
            "variant": ["zscore"] * 8,
            "n_train": [32, 32, 32, 32, 32, 21, 21, 22],
            "n_test": [8, 8, 8, 8, 8, 11, 11, 10],
        }
    )
    audit_path = root / "reports" / "tables" / "fold_pipeline_audit.csv"
    audit.to_csv(audit_path, index=False)

    # Poison: outcome files next to the inputs, never to be opened.
    poison = {
        interim / "cohort.parquet",
        interim / "covariates_baseline.parquet",
        interim / "converter_followup.parquet",
        interim / "decline_slopes.parquet",
    }
    for path in poison:
        pd.DataFrame(
            {"RID": [1, 2], "event": [0, 1], "time_to_event_days": [800, 400]}
        ).to_parquet(path)

    figures = root / "reports" / "figures"
    base = {
        "seed": 42,
        "splits": {"n_outer": 5, "n_inner": 3, "repeated": {"seeds": [42, 43]}},
        "data": {
            "outputs": {
                "pathway_mask_npz": str(processed / "pathway_mask.npz"),
                "pathway_meta_parquet": str(processed / "pathway_meta.parquet"),
                "cohort_parquet": str(interim / "cohort.parquet"),
                "covariates_parquet": str(interim / "covariates_baseline.parquet"),
            }
        },
    }
    cfg_masks = OmegaConf.create(
        {
            **base,
            "mask_figures": {
                "masks_dir": str(masks_dir),
                "pathway_mask_npz": str(processed / "pathway_mask.npz"),
                "pathway_meta_parquet": str(processed / "pathway_meta.parquet"),
                "masks_audit_log": str(logs / "masks_audit.txt"),
                "expert": "expert_tau1",
                "expert_variant": "expert_tau08",
                "families": {
                    "perm": 5,
                    "perm_strict": 1,
                    "perm_uniform": None,
                    "curveball": None,
                },
                "pair_examples": ["perm_s0001", "curveball_s0001"],
                "jaccard_threshold": 0.05,
                "expected": {
                    "K": k,
                    "n_covered": n_assigned,
                    "nnz": int(expert.sum()),
                    "n_unassigned": p - n_assigned,
                    "n_strata_perm": 3,
                    "n_pathways_before_dedup": k + 3,
                },
                "figure": str(figures / "stage3_masks_v1.pdf"),
                "table": str(root / "reports" / "tables" / "mask_summary.csv"),
                "log": str(logs / "mask_figures.txt"),
                "preview_png_dir": None,
            },
        }
    )
    real = OmegaConf.load(_ROOT / "configs" / "method_diagrams.yaml")
    cfg_diagrams = OmegaConf.create(
        {
            **base,
            "method_diagrams": {
                "masks_dir": str(masks_dir),
                "expert": "expert_tau1",
                "fold_audit_table": str(audit_path),
                "tabpfn_config": str(_ROOT / "configs" / "model" / "tabpfn.yaml"),
                "min_stratum_size": 5,
                "design": OmegaConf.to_container(real.method_diagrams.design),
                "figures": {
                    name: str(figures / f"stage3_{name}_v1.pdf")
                    for name in (
                        "study_design",
                        "nested_cv",
                        "pathway_ae",
                        "mask_construction",
                        "tabpfn_intervals",
                    )
                },
                "log": str(logs / "method_diagrams.txt"),
                "preview_png_dir": None,
            },
        }
    )
    return cfg_masks, cfg_diagrams, poison


def test_mask_figures_read_no_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both figure scripts run on metadata only and never open an outcome file."""
    cfg_masks, cfg_diagrams, poison = _synthetic_project(tmp_path)
    reads: list[Path] = []

    def spy(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(path: Any, *args: Any, **kwargs: Any) -> Any:
            reads.append(Path(str(path)).resolve())
            return original(path, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(pd, "read_parquet", spy(pd.read_parquet))
    monkeypatch.setattr(pd, "read_csv", spy(pd.read_csv))
    monkeypatch.setattr(np, "load", spy(np.load))
    monkeypatch.setattr(sp, "load_npz", spy(sp.load_npz))

    table = _load_script("masks", monkeypatch).run(cfg_masks)
    numbers = _load_script("diagrams", monkeypatch).run(cfg_diagrams)

    poisoned = {p.resolve() for p in poison}
    assert poisoned.isdisjoint(reads), "an outcome file was opened"
    allowed_dirs = {
        Path(cfg_masks.mask_figures.masks_dir).resolve(),
        Path(cfg_masks.mask_figures.pathway_mask_npz).resolve().parent,
        Path(cfg_diagrams.method_diagrams.fold_audit_table).resolve().parent,
    }
    assert all(r.parent in allowed_dirs for r in reads), sorted(
        {str(r.parent) for r in reads}
    )

    # Outputs and a few values.
    mf = cfg_masks.mask_figures
    for key in ("figure", "table", "log"):
        assert Path(str(mf[key])).exists(), key
    assert set(table["mask"]) >= {"expert_tau1", "perm", "curveball"}
    expert_row = table.set_index("mask").loc["expert_tau1"]
    assert expert_row["K"] == 8 and expert_row["covered_proteins"] == 30
    perm_row = table.set_index("mask").loc["perm"]
    assert perm_row["n_gram_equal"] == perm_row["n_masks"] == 2
    log_text = Path(str(mf.log)).read_text(encoding="utf-8")
    assert "K (expert_tau1)" in log_text and "MATCH" in log_text
    for path in cfg_diagrams.method_diagrams.figures.values():
        assert Path(str(path)).exists(), path
    assert numbers["K"] == 8 and numbers["n_unassigned"] == 10
    assert numbers["n_patients"] == 40 and numbers["J"] == 2 * 5


def test_parse_masks_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_script("masks", monkeypatch)
    text = (
        "  perm: 999 masks, strata 11\n"
        "    frac kept             0.0768 (sd 0.0037) [0.0674, 0.0914]\n"
        "  curveball: 30 masks, strata -\n"
        "    frac kept             0.0707 (sd 0.0013) [0.0684, 0.0737]\n"
    )
    got = script.parse_masks_audit(text)
    assert got["perm"] == {"n_masks": 999.0, "n_strata": 11.0, "frac_kept_mean": 0.0768}
    assert np.isnan(got["curveball"]["n_strata"])
    assert got["curveball"]["frac_kept_mean"] == 0.0707
