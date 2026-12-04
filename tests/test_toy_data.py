"""Tests for the random toy dataset and the toy pipeline run.

The generator (``scripts/make_toy_data.py``) and the runner
(``scripts/run_toy_pipeline.py``) are imported as modules. Everything is
written under ``tmp_path``: no test reads or writes the project's data,
reports or outputs folders.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from tfm.utils.io import project_root
from tfm.utils.logging import LOG_DIR_ENV, _build_log_path

_ROOT = project_root()
_SCRIPTS = _ROOT / "scripts"
_CONFIGS = _ROOT / "configs"

#: A small main cohort (the generator checks it with the cohort builder).
_PARTICIPANTS: dict[str, Any] = {
    "mci_converters": 14,
    "mci_censored": 13,
    "mci_short_followup": 4,
    "mci_no_followup": 2,
    "mci_late_sample": 2,
    "mci_no_sample": 2,
    "cn": 3,
    "ad": 3,
    "n_reverters": 2,
}

#: A small proteome for the layout test (the SomaScan loader itself requires
#: 7,005 human protein analytes, so the pipeline test keeps the default).
_SMALL_PROTEOME: dict[str, Any] = {
    "n_aptamers": 400,
    "n_genes": 360,
    "n_multi_gene": 5,
    "n_ungeneable": 3,
    "n_symbol_from_uniprot": 4,
    "n_plates": 4,
}
_SMALL_PATHWAYS: dict[str, Any] = {
    "n_modules": 5,
    "module_size_range": [20, 40],
    "n_risk_modules": 1,
    "n_too_large": 0,
}


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


@pytest.fixture
def toy_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send the timestamped logs of this test to ``tmp_path``.

    Set before the scripts are imported, so their own default (the project's
    ``data/toy`` folder) is never used; ``PYTHONHASHSEED``, which the
    scripts' seeding sets, is restored afterwards.
    """
    logs = tmp_path / "logs"
    monkeypatch.setenv(LOG_DIR_ENV, str(logs))
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    return logs


def _load(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import a script as a module (registered only for this test)."""
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def hydra_context() -> Iterator[None]:
    """A clean global Hydra state around the test."""
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def _compose(config_name: str, overrides: list[str]) -> DictConfig:
    """Compose a project config the way ``@hydra.main`` would."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONFIGS)):
        cfg = compose(
            config_name=config_name, overrides=overrides, return_hydra_config=True
        )
    HydraConfig.instance().set_config(cfg)
    return cfg


def _toy_block(root: Path, *, small: bool, seed: int = 20260) -> DictConfig:
    """The ``toy`` block of ``configs/toy_data.yaml`` with test sizes."""
    toy = OmegaConf.load(_CONFIGS / "toy_data.yaml").toy
    toy.root = str(root)
    toy.seed = seed
    toy.participants = OmegaConf.merge(toy.participants, _PARTICIPANTS)
    if small:
        toy.proteome = OmegaConf.merge(toy.proteome, _SMALL_PROTEOME)
        toy.pathways = OmegaConf.merge(toy.pathways, _SMALL_PATHWAYS)
    assert isinstance(toy, DictConfig)
    return toy


def _file_hashes(root: Path) -> dict[str, str]:
    """sha256 of every file under ``root``, by relative path."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _is_under(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or inside it."""
    resolved, target = path.resolve(), folder.resolve()
    return resolved == target or target in resolved.parents


def _path_leaves(node: Any) -> Iterator[str]:
    """Every string leaf of a resolved config node."""
    if isinstance(node, dict):
        for value in node.values():
            yield from _path_leaves(value)
    elif isinstance(node, list):
        for value in node:
            yield from _path_leaves(value)
    elif isinstance(node, str):
        yield node


# -----------------------------------------------------------------------------
# Log folder, toy folder checks and runner helpers.
# -----------------------------------------------------------------------------


def test_log_dir_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``TFM_LOG_DIR`` moves the timestamped logs; unset, nothing changes."""
    monkeypatch.setenv(LOG_DIR_ENV, str(tmp_path / "toy_logs"))
    path = _build_log_path("tfm.some.module")
    assert path.parent == tmp_path / "toy_logs"
    assert path.parent.is_dir()
    assert path.name.endswith("_tfm.some.module.log")

    for unset in ("", "   "):
        monkeypatch.setenv(LOG_DIR_ENV, unset)
        assert _build_log_path("x").parent == _ROOT / "reports" / "logs"
    monkeypatch.delenv(LOG_DIR_ENV)
    assert _build_log_path("x").parent == _ROOT / "reports" / "logs"


def test_toy_root_refuses_project_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_logs: Path
) -> None:
    """The toy folder can never be one of the project's own folders."""
    generator = _load("make_toy_data", monkeypatch)
    for bad in (
        _ROOT,
        _ROOT / "data",
        _ROOT / "reports",
        _ROOT / "outputs",
        _ROOT / "data" / "raw",
        _ROOT / "data" / "interim" / "toy",
        _ROOT / "data" / "processed" / "x" / "y",
        _ROOT / "data" / "external",
    ):
        with pytest.raises(ValueError, match="Refusing"):
            generator.check_toy_root(bad)
    generator.check_toy_root(tmp_path / "toy")
    generator.check_toy_root(_ROOT / "data" / "toy")

    toy = _toy_block(_ROOT / "data" / "processed" / "toy", small=True)
    with pytest.raises(ValueError, match="Refusing"):
        generator.write_toy_dataset(toy)


def test_runner_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_logs: Path
) -> None:
    """Every step is redirected to the toy folder and gets null split pins."""
    _load("make_toy_data", monkeypatch)
    runner = _load("run_toy_pipeline", monkeypatch)
    root = tmp_path / "toy"
    plain = runner.Step("cohort", "01_build_cohort.py", True, ())
    overrides = runner.common_overrides(root, plain, 2)
    assert f"paths.data='{root.as_posix()}'" in overrides
    assert f"paths.reports='{(root / 'reports').as_posix()}'" in overrides
    assert f"paths.adni_data_dir='{(root / 'raw' / 'adni').as_posix()}'" in overrides
    assert "nested_cv.n_jobs=2" in overrides
    assert "splits.repeated.sha256=null" in overrides

    pinned = runner.Step(
        "repeated_splits",
        "03e_make_repeated_splits.py",
        True,
        ("splits.repeated.sha256=[{cv_splits_sha256},null,null,null,null]",),
    )
    assert not any(
        o.startswith("splits.repeated.sha256=")
        for o in runner.common_overrides(root, pinned, 2)
    )
    serial = runner.Step(
        "clinical", "04_train_baselines.py", True, ("nested_cv.n_jobs=1",)
    )
    assert "nested_cv.n_jobs=2" not in runner.common_overrides(root, serial, 2)
    for bad in ("paths.data=/elsewhere", "hydra.run.dir=x", "data.files.adnimerge=y"):
        bad_steps = OmegaConf.create(
            {
                "steps": [
                    {
                        "name": "x",
                        "script": "01_build_cohort.py",
                        "quick": True,
                        "overrides": [bad],
                    }
                ]
            }
        )
        with pytest.raises(ValueError, match="cannot override"):
            runner.read_steps(bad_steps, root)
    with pytest.raises(FileNotFoundError, match="splits"):
        runner.resolve_step_overrides(pinned, root)
    splits = root / "processed" / "cv_splits.pkl"
    splits.parent.mkdir(parents=True)
    splits.write_bytes(b"toy splits")
    digest = hashlib.sha256(b"toy splits").hexdigest()
    assert runner.resolve_step_overrides(pinned, root) == (
        f"splits.repeated.sha256=[{digest},null,null,null,null]",
    )
    assert runner.resolve_step_overrides(plain, root) == ()

    env = runner.step_environment(root)
    assert env["ADNI_DATA_DIR"] == str(root / "raw" / "adni")
    assert env[LOG_DIR_ENV] == str(root / "reports" / "logs")

    pipeline = OmegaConf.load(_CONFIGS / "toy_data.yaml").pipeline
    steps = runner.read_steps(pipeline, root)
    assert [s.name for s in runner.select_steps(steps, quick=False, only=None)] == [
        str(s.name) for s in pipeline.steps
    ]
    quick = runner.select_steps(steps, quick=True, only=None)
    assert quick and all(s.quick for s in quick)
    assert [s.name for s in runner.select_steps(steps, quick=False, only=["log2"])] == [
        "log2"
    ]
    with pytest.raises(ValueError, match="Unknown steps"):
        runner.select_steps(steps, quick=False, only=["no_such_step"])
    for step in steps:
        assert not any("{root}" in o for o in step.overrides)

    with pytest.raises(RuntimeError, match="marker"):
        runner.clean_outputs(tmp_path)
    toy = tmp_path / "marked"
    for folder in ("raw/adni", "external/pathways", "interim/folds", "reports/logs"):
        (toy / folder).mkdir(parents=True)
        (toy / folder / "file.txt").write_text("x", encoding="utf-8")
    (toy / runner.MARKER_FILE).write_text("toy", encoding="utf-8")
    removed = runner.clean_outputs(toy)
    assert sorted(p.name for p in removed) == ["interim", "reports"]
    assert (toy / "raw" / "adni" / "file.txt").is_file()
    assert (toy / "external" / "pathways" / "file.txt").is_file()
    assert not (toy / "interim").exists() and not (toy / "reports").exists()


# -----------------------------------------------------------------------------
# The toy dataset.
# -----------------------------------------------------------------------------


def test_toy_dataset_layout_and_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_logs: Path
) -> None:
    """The files have the real names and columns and depend on the seed only."""
    generator = _load("make_toy_data", monkeypatch)
    first = generator.write_toy_dataset(_toy_block(tmp_path / "a", small=True))
    generator.write_toy_dataset(_toy_block(tmp_path / "b", small=True))
    generator.write_toy_dataset(_toy_block(tmp_path / "c", small=True, seed=7))

    hashes = _file_hashes(tmp_path / "a")
    assert hashes == _file_hashes(tmp_path / "b")
    other = _file_hashes(tmp_path / "c")
    assert other.keys() == hashes.keys()
    assert other["raw/adni/ADNIMERGE_27Apr2026.csv"] != (
        hashes["raw/adni/ADNIMERGE_27Apr2026.csv"]
    )

    files = OmegaConf.load(_CONFIGS / "toy_data.yaml").toy.files
    adni = OmegaConf.to_container(
        OmegaConf.load(_CONFIGS / "data" / "adni.yaml").files, resolve=False
    )
    assert isinstance(adni, dict)
    for key in ("adnimerge", "somascan_matrix", "somascan_manifest"):
        assert str(adni[key]).endswith("/" + str(files[key]))
    expected = {
        f"raw/adni/{files.adnimerge}",
        f"raw/adni/{files.somascan_matrix}",
        f"raw/adni/{files.somascan_manifest}",
        "raw/adni/README.md",
        f"external/pathways/{files.kegg_gmt}",
        f"external/pathways/{files.reactome_gmt}",
        "external/pathways/id_mapping.parquet",
        "external/pathways/MANIFEST.json",
        "README.md",
        ".gitignore",
        generator.MARKER_FILE,
    }
    assert set(hashes) == expected
    root = tmp_path / "a"
    assert (root / ".gitignore").read_text(encoding="utf-8") == "*\n"
    assert "random" in (root / "README.md").read_text(encoding="utf-8")

    raw = root / "raw" / "adni"
    adnimerge = pd.read_csv(raw / str(files.adnimerge), low_memory=False)
    assert list(adnimerge.columns) == list(generator.ADNIMERGE_COLUMNS)
    matrix = pd.read_csv(raw / str(files.somascan_matrix), nrows=5)
    manifest = pd.read_csv(raw / str(files.somascan_manifest))
    meta = list(generator.MATRIX_METADATA_COLUMNS)
    assert list(matrix.columns[: len(meta)]) == meta
    assert list(matrix.columns[len(meta) :]) == manifest["Analytes"].tolist()
    human = (manifest["Organism"] == "Human") & (manifest["Type"] == "Protein")
    assert int(human.sum()) == _SMALL_PROTEOME["n_aptamers"]
    assert manifest["SeqId"].is_unique

    n_main = _PARTICIPANTS["mci_converters"] + _PARTICIPANTS["mci_censored"]
    assert first.n_cohort == n_main
    assert first.n_events == _PARTICIPANTS["mci_converters"]
    assert first.n_analytes == len(manifest)

    pathways = root / "external" / "pathways"
    for name in (files.kegg_gmt, files.reactome_gmt):
        for line in (pathways / str(name)).read_text(encoding="utf-8").splitlines():
            pathway_id, _, *members = line.split("\t")
            assert pathway_id.startswith(("hsa", "R-HSA-"))
            assert members
    mapping = pd.read_parquet(pathways / "id_mapping.parquet")
    assert {"uniprot", "entrez_gene_symbol"} <= set(mapping.columns)
    manifest_json = json.loads((pathways / "MANIFEST.json").read_text("utf-8"))
    assert {"kegg_version", "reactome_version"} <= set(manifest_json)


# -----------------------------------------------------------------------------
# The first pipeline steps on toy data.
# -----------------------------------------------------------------------------


def test_toy_first_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    toy_logs: Path,
    hydra_context: None,
) -> None:
    """Cohort, covariates and SomaScan load run on toy data, under the toy root.

    Each script's config is composed with the runner's overrides and its
    ``main`` is called in this process; before that, every path of the
    composed config is checked to lie under the toy folder.
    """
    generator = _load("make_toy_data", monkeypatch)
    runner = _load("run_toy_pipeline", monkeypatch)
    root = tmp_path / "toy"
    generator.write_toy_dataset(_toy_block(root, small=False))

    steps = {
        s.name: s
        for s in runner.read_steps(
            OmegaConf.load(_CONFIGS / "toy_data.yaml").pipeline, root
        )
    }
    scripts = {
        "cohort": ("01_build_cohort", "build_cohort"),
        "covariates": ("01b_extract_covariates", "extract_covariates"),
        "somascan_load": ("02_load_somascan", "load_somascan"),
    }
    for name, (script, config_name) in scripts.items():
        step = steps[name]
        assert step.script == f"{script}.py"
        overrides = [
            o
            for o in runner.common_overrides(root, step, 1)
            if not o.startswith("hydra.")
        ]
        cfg = _compose(config_name, [*overrides, *step.overrides])
        resolved = OmegaConf.to_container(cfg.data, resolve=True)
        paths = OmegaConf.to_container(cfg.paths, resolve=True)
        assert isinstance(paths, dict)
        for key in ("data", "raw", "interim", "processed", "external", "reports"):
            assert _is_under(Path(str(paths[key])), root), key
        assert _is_under(Path(str(paths["adni_data_dir"])), root)
        for leaf in _path_leaves(resolved):
            if Path(leaf).is_absolute():
                assert _is_under(Path(leaf), root), leaf
        spec = importlib.util.spec_from_file_location(
            f"toy_step_{name}", _SCRIPTS / f"{script}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        module.main(cfg)

    interim = root / "interim"
    cohort = pd.read_parquet(interim / "cohort.parquet")
    n_main = _PARTICIPANTS["mci_converters"] + _PARTICIPANTS["mci_censored"]
    assert len(cohort) == n_main
    assert int(cohort["event"].sum()) == _PARTICIPANTS["mci_converters"]
    covariates = pd.read_parquet(interim / "covariates_baseline.parquet")
    assert len(covariates) == n_main
    assert covariates["abeta42"].notna().all()
    raw = pd.read_parquet(interim / "somascan_raw.parquet")
    assert raw.shape == (n_main, 7005)
    for log in ("cohort_stats.txt", "covariates_extraction.txt", "somascan_qc.txt"):
        assert (root / "reports" / "logs" / log).is_file()
    assert any(toy_logs.glob("*.log"))
