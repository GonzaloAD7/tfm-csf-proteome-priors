"""Tests of ``scripts/03h_fold_cache.py`` (PC1-removed fold matrices).

The 339-patient synthetic project of ``tests/test_coxnet.py`` (80 proteins,
the five split files) with the real ``fold_cache`` block of
``configs/fold_cache.yaml`` and a dominant-axis reference computed here from
the main fold matrices, as the dominant-axis diagnostic does. Nothing reads
ADNI data; assertion messages give counts only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from joblib.externals import cloudpickle
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits

from tests.test_coxnet import _synthetic_project
from tfm.data.fold_pipeline import (
    fold_cache_dir,
    fold_matrices,
    iter_folds,
    read_fold_inputs,
)
from tfm.data.repeated_splits import load_repeated_splits

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "03h_fold_cache.py"


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """The script as a module. Its worker function is pickled by value, as
    when the script runs as ``__main__``: loky workers cannot import a module
    loaded from a file path."""
    spec = importlib.util.spec_from_file_location("fold_cache_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    cloudpickle.register_pickle_by_value(module)
    yield module
    cloudpickle.unregister_pickle_by_value(module)


def _recording(original: Any, reads: list[Path]) -> Any:
    """``original`` (a pandas reader) that records the path it reads."""

    def recorder(path: Any, *args: Any, **kwargs: Any) -> Any:
        reads.append(Path(str(path)))
        return original(path, *args, **kwargs)

    return recorder


def _project(root: Path) -> tuple[DictConfig, pd.Series]:
    """The synthetic project with the project's ``fold_cache`` block (its
    ``${paths.*}`` interpolations resolved against this project)."""
    cfg, _, rids = _synthetic_project(root, gate_open=False)
    cfg.paths = {
        "tables": str(root / "reports" / "tables"),
        "logs": str(root / "reports" / "logs"),
    }
    cfg.fold_cache = OmegaConf.load(_ROOT / "configs" / "fold_cache.yaml").fold_cache
    cfg.fold_cache.n_jobs = 2  # the loky (process-pool) path
    return cfg, rids


def _write_reference(cfg: DictConfig, shift: float = 0.0) -> pd.DataFrame:
    """A dominant-axis-like table: PC1 share of each outer train fold of
    repetition 1, from the main (not PC1-removed) z-scored train matrix by an
    SVD in float64, written with 6 decimals and repeated over two masks."""
    inputs = read_fold_inputs(
        Path(cfg.data.outputs.somascan_log2_parquet),
        Path(cfg.data.outputs.batch_metadata_parquet),
    )
    splits = load_repeated_splits(cfg)
    rows = []
    for spec in iter_folds({1: splits[1]}, "outer"):
        X = fold_matrices(inputs, spec).X_train.to_numpy(dtype=np.float64)
        s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
        share = float(s[0] ** 2 / np.sum(s**2))
        for mask in ("expert_tau1", "perm_s0001"):
            rows.append(
                {
                    "rep": 1,
                    "outer_fold": int(spec.outer),
                    "mask_id": mask,
                    "var_pc1": round(share + (shift if spec.outer == 2 else 0.0), 6),
                }
            )
    table = pd.DataFrame(rows)
    path = Path(str(cfg.fold_cache.dominant_axis_table))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6f")
    return table


def _cache_files(cache: Path) -> dict[str, str]:
    return {
        p.relative_to(cache).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(cache.rglob("zscore_nopc1_*"))
    }


def test_check_pc1_shares(script: Any) -> None:
    """Outer folds only, within the tolerance, a missing fold fails."""
    table = pd.DataFrame(
        {
            "level": ["outer", "outer", "inner"],
            "rep": [1, 1, 1],
            "outer": [0, 1, 0],
            "pc1_explained_variance": [0.1860004, 0.19, 0.5],
        }
    )
    reference = pd.DataFrame(
        {"rep": [1, 1, 1], "outer_fold": [0, 0, 1], "var_pc1": [0.186, 0.186, 0.19]}
    )
    lines, ok = script.check_pc1_shares(table, reference, 1e-6)
    assert ok and len(lines) == 2 and all("MATCH" in line for line in lines)
    lines, ok = script.check_pc1_shares(table, reference, 1e-7)
    assert not ok and "DIFFER" in lines[0]
    lines, ok = script.check_pc1_shares(table, reference.iloc[:2], 1e-6)
    assert not ok and "not in the reference" in lines[1]


def test_fold_specs_refusals(script: Any) -> None:
    with pytest.raises(ValueError, match="not in the splits"):
        script.fold_specs({1: []}, [2], ["outer"])
    with pytest.raises(ValueError, match="repeat"):
        script.fold_specs({1: []}, [1], ["outer", "outer"])


def test_fold_cache_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: Any
) -> None:
    """The script builds the PC1-removed matrices of repetition 1 (5 outer and
    15 inner folds, 60 files) equal bit for bit to a fresh pipeline run, logs
    aggregates only and checks the outer PC1 shares against the reference; a
    rerun reads every fold from the cache and leaves the files byte-identical,
    reading nothing but the proteome, the plates, the cache and the reference
    (outcome-free); a failed check raises after writing the log."""
    cfg, rids = _project(tmp_path)
    reference = _write_reference(cfg)
    assert reference["var_pc1"].between(0.0, 1.0).all()
    cache = Path(cfg.data.outputs.fold_cache_dir)

    table = script.run_fold_cache(cfg)
    assert len(table) == 20 and not table["cache_hit"].any()
    assert (table["level"] == "outer").sum() == 5 and table["pc1_removed"].all()
    files = _cache_files(cache)
    assert len(files) == 60 and all(f.startswith("rep1/") for f in files)
    assert not list(cache.rglob("zscore_train.parquet"))  # only the variant built
    log_path = tmp_path / "reports" / "logs" / "fold_cache_nopc1.txt"
    log = log_path.read_text(encoding="utf-8")
    assert "variant 'zscore_nopc1'" in log and "FAIL" not in log
    assert log.count("MATCH") == 5 and "60 of 60 cache files present" in log
    tokens = set(log.replace(",", " ").replace("[", " ").replace("]", " ").split())
    assert not {str(int(r)) for r in rids} & tokens, "the log has patient ids"

    # Exactly the matrices a run would build itself (one BLAS thread).
    inputs = read_fold_inputs(
        Path(cfg.data.outputs.somascan_log2_parquet),
        Path(cfg.data.outputs.batch_metadata_parquet),
    )
    splits = load_repeated_splits(cfg)
    for level in ("outer", "inner"):
        for spec in iter_folds({1: splits[1]}, level):
            with threadpool_limits(limits=1):
                fresh = fold_matrices(inputs, spec, remove_pc1=True)
            folder = fold_cache_dir(cache, spec.rep, spec.outer, spec.inner)
            for side, frame in (("train", fresh.X_train), ("test", fresh.X_test)):
                cached = pd.read_parquet(folder / f"zscore_nopc1_{side}.parquet")
                pd.testing.assert_frame_equal(cached, frame, check_exact=True)

    # Rerun in one process: every fold a cache hit, files untouched, and only
    # the proteome, the plates, the cache and the reference are read.
    reads: list[Path] = []
    cfg.fold_cache.n_jobs = 1
    with monkeypatch.context() as patch:
        for reader in ("read_parquet", "read_csv"):
            patch.setattr(pd, reader, _recording(getattr(pd, reader), reads))
        again = script.run_fold_cache(cfg)
    assert again["cache_hit"].all() and _cache_files(cache) == files
    assert len(reads) >= 2 * 20 + 3
    allowed = (
        Path(cfg.data.outputs.somascan_log2_parquet),
        Path(cfg.data.outputs.batch_metadata_parquet),
        Path(str(cfg.fold_cache.dominant_axis_table)),
    )
    for path in reads:
        assert path in allowed or cache in path.parents, path.name
    assert "cache hits 20 of 20" in log_path.read_text(encoding="utf-8")

    # A reference that disagrees in one fold: the log is written, then it raises.
    _write_reference(cfg, shift=1e-3)
    log_path.unlink()
    with pytest.raises(RuntimeError, match="checks failed"):
        script.run_fold_cache(cfg)
    log = log_path.read_text(encoding="utf-8")
    assert log.count("DIFFER") == 1 and "FAIL outer PC1 shares" in log
    assert _cache_files(cache) == files
