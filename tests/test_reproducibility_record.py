"""Tests of the reproducibility record.

The helpers of :mod:`tfm.utils.provenance` against hashlib and hand cases,
and ``scripts/11_reproducibility_record.py`` on a small synthetic project
(never real data): every kind of pin is checked, a tampered file, fold-cache
metadata or data fingerprint is caught, nothing but the log is written when a
check fails, a rerun gives byte-identical tables, ``verify`` compares a fresh
record with the written one, and no machine path reaches the outputs. The last
test reads the record written on the real project and skips without it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from tfm.data.fold_pipeline import PIPELINE_VERSION
from tfm.utils.provenance import (
    RECORD_COLUMNS,
    Record,
    check_members,
    collection_digest,
    collection_record,
    compare_records,
    file_record,
    is_sha256,
    posix_relative,
    sha256_file,
    status_of,
)

ROOT = Path(__file__).resolve().parents[1]
FP_PROTEOME = "a" * 64
FP_CLINICAL = "b" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _script() -> ModuleType:
    name = "reproducibility_record_script"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "11_reproducibility_record.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The script defines dataclasses, which look their module up in sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------------------------
# Helpers of tfm.utils.provenance.
# -----------------------------------------------------------------------------


def test_sha256_file_and_collection_digest(tmp_path: Path) -> None:
    data = b"x" * (3 * (1 << 20) + 17)  # more than one chunk
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    assert sha256_file(path) == _sha(data)
    assert is_sha256(_sha(data)) and not is_sha256("A" * 64) and not is_sha256(3)

    entries = {"b/2.txt": _sha(b"2"), "a/1.txt": _sha(b"1")}
    lines = f"{_sha(b'1')}  a/1.txt\n{_sha(b'2')}  b/2.txt\n"
    assert collection_digest(entries) == _sha(lines.encode())
    assert collection_digest(dict(reversed(list(entries.items())))) == (
        collection_digest(entries)
    )
    with pytest.raises(ValueError):
        collection_digest({})
    with pytest.raises(ValueError):
        collection_digest({"a\\b.txt": _sha(b"1")})
    with pytest.raises(ValueError):
        collection_digest({"a.txt": "zz"})
    assert posix_relative(tmp_path / "d" / "e.txt", tmp_path) == "d/e.txt"
    with pytest.raises(ValueError):
        posix_relative(tmp_path, tmp_path / "d")


def test_status_and_file_record(tmp_path: Path) -> None:
    assert status_of(None, "a" * 64) == "missing"
    assert status_of("a" * 64, None) == "unpinned"
    assert status_of("a" * 64, "a" * 64) == "match"
    assert status_of("a" * 64, "b" * 64) == "mismatch"

    path = tmp_path / "f.txt"
    path.write_bytes(b"hello")
    rec = file_record("g", path, "f.txt", pin=_sha(b"hello"), pin_source="cfg")
    assert (rec.status, rec.n_files, rec.n_bytes, rec.pin_source) == (
        "match",
        1,
        5,
        "cfg",
    )
    assert file_record("g", path, "f.txt").status == "unpinned"
    assert file_record("g", path, "f.txt", pin="c" * 64).status == "mismatch"
    missing = file_record("g", tmp_path / "no.txt", "no.txt", pin="c" * 64)
    assert (missing.status, missing.sha256) == ("missing", "")
    with pytest.raises(ValueError):
        file_record("g", path, "f.txt", pin="not-a-hash")
    assert tuple(rec.as_row()) == RECORD_COLUMNS
    with pytest.raises(ValueError):
        Record("g", "p", "folder", 0, 0, "", "", "match")
    with pytest.raises(ValueError):
        Record("g", "p", "file", 0, 0, "", "", "fine")


def test_check_members_and_compare(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    for name in ("a", "b", "c"):
        (folder / name).write_bytes(name.encode())
    expected = {
        "m/a": _sha(b"a"),
        "m/b": _sha(b"other"),  # differs
        "m/z": _sha(b"z"),  # missing
    }
    check = check_members(tmp_path, expected, sorted(folder.iterdir()))
    assert (check.mismatched, check.missing, check.unlisted) == (
        ("m/b",),
        ("m/z",),
        ("m/c",),
    )
    assert not check.ok
    rec = collection_record("g", "m/*", check, pin_source="manifest", what="it")
    assert rec.status == "mismatch" and rec.n_files == 3
    assert "1 differ, 1 missing, 1 not listed" in rec.note

    good = {f"m/{n}": _sha(n.encode()) for n in ("a", "b", "c")}
    ok = check_members(tmp_path, good, sorted(folder.iterdir()))
    rec = collection_record("g", "m/*", ok, pin_source="manifest", what="it")
    assert rec.status == "match" and rec.sha256 == collection_digest(good)
    assert rec.note == "3 of 3 members match it"

    written = [
        {"path": "p1", "sha256": "a" * 64},
        {"path": "p2", "sha256": "b" * 64},
        {"path": "p3", "sha256": "c" * 64},
        {"path": "p4", "sha256": ""},
    ]
    current = [
        Record("g", "p1", "file", 1, 1, "a" * 64, "", "unpinned"),
        Record("g", "p2", "file", 1, 1, "d" * 64, "", "unpinned"),
        Record("g", "p4", "file", 1, 1, "e" * 64, "", "unpinned"),
        Record("g", "p5", "file", 1, 1, "f" * 64, "", "unpinned"),
    ]
    out = compare_records(written, current)
    assert out == {
        "match": ["p1"],
        "mismatch": ["p2"],
        "missing": ["p3", "p4"],
        "extra": ["p5"],
    }


# -----------------------------------------------------------------------------
# The script on a synthetic project.
# -----------------------------------------------------------------------------


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _sha(data)


def _project(root: Path) -> DictConfig:
    """A tiny project with every kind of artifact the record reads."""
    data = root / "data"
    ext = data / "external"
    tables = root / "reports" / "tables"
    logs = root / "reports" / "logs"
    configs = root / "configs"
    (configs / "model").mkdir(parents=True)

    _write(root / "adni" / "A.csv", b"a,b\n1,2\n")
    _write(root / "adni" / "B.pdf", b"%PDF fake")
    _write(ext / "pathways" / "k.gmt", b"P\tdesc\tG1\tG2\n")
    source: dict[str, Any] = {"dir": "${paths.external}/aptamer_reliability"}
    for key, name in (
        ("archive", "s.zip"),
        ("member", "m.zip"),
        ("workbook", "w.xlsx"),
    ):
        source[key] = name
        source[f"{key}_sha256"] = _write(
            ext / "aptamer_reliability" / name, name.encode()
        )
    OmegaConf.save(
        OmegaConf.create({"aptamer_reliability": {"source": source}}),
        configs / "aptamer_reliability.yaml",
    )
    w1 = _write(ext / "tabpfn_weights" / "w1.safetensors", b"w1" * 50)
    w2 = _write(ext / "tabpfn_weights" / "w2.ckpt", b"w2" * 50)
    OmegaConf.save(
        OmegaConf.create(
            {
                "seed": "${seed}",
                "models": {
                    "m1": {"file": "w1.safetensors", "sha256": w1},
                    "m2": {"file": "w2.ckpt", "sha256": w2},
                },
                "regressors": {"r1": {"file": "w1.safetensors", "sha256": w1}},
                "unpinned": {"w3.ckpt": "e" * 64},
            }
        ),
        configs / "model" / "tabpfn.yaml",
    )

    log2 = _write(data / "interim" / "somascan_log2.parquet", b"log2 bytes")
    batch = _write(data / "interim" / "batch_metadata.parquet", b"batch bytes")
    _write(data / "interim" / "cohort.parquet", b"cohort bytes")
    fold_input = _sha(f"log2={log2};batch={batch}".encode("ascii"))
    split1 = _write(data / "processed" / "cv_splits.pkl", b"split 1")
    split2 = _write(data / "processed" / "cv_splits_rep2.pkl", b"split 2")
    _write(data / "processed" / "pathway_mask.npz", b"mask")

    masks = data / "processed" / "masks"
    listed = {
        name: _write(masks / name, name.encode() * 3)
        for name in ("expert_tau1.npz", "perm_s0001.npz", "unassigned_rows.npy")
    }
    pd.DataFrame({"file": list(listed), "sha256": list(listed.values())}).to_csv(
        masks / "manifest.csv", index=False
    )
    manifest_sha = sha256_file(masks / "manifest.csv")
    reliable = _write(
        data / "processed" / "aptamer_reliability" / "reliable.txt", b"1\n"
    )
    coexp = data / "interim" / "coexp"
    cx = _write(coexp / "rep1_outer0_v01.npz", b"coexp")
    pd.DataFrame({"file": ["rep1_outer0_v01.npz"], "sha256": [cx]}).to_csv(
        coexp / "manifest.csv", index=False
    )
    folds = data / "interim" / "folds" / "rep1" / "outer0"
    meta = {
        "files": {
            "train": _write(folds / "zscore_train.parquet", b"train matrix"),
            "test": _write(folds / "zscore_test.parquet", b"test matrix"),
        },
        "input_sha256": fold_input,
        "pipeline_version": PIPELINE_VERSION,
        "audit": {"seconds_total": 1.25},
    }
    (folds / "zscore_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    predictions = data / "processed" / "predictions"
    stores = []
    for arm, fingerprint, proteome in (
        ("arm_p", FP_PROTEOME, True),
        ("arm_c", FP_CLINICAL, False),
    ):
        files = {
            "predictions": _write(predictions / f"{arm}.parquet", f"p {arm}".encode()),
            "inner": _write(predictions / "inner" / f"{arm}.parquet", arm.encode()),
            "fold_table": _write(tables / "folds" / f"{arm}.csv", b"rep,c\n1,0.7\n"),
            "artifact:coef": _write(
                predictions / "artifacts" / f"{arm}__coef.parquet", b"coef"
            ),
        }
        store_meta = {
            "store_name": arm,
            "files": files,
            "identity": {
                "data_fingerprint": fingerprint,
                "arm_config_sha256": "c" * 64,
                "runner_version": 1,
                "seeds": [0, 1] if proteome else [],
            },
            "arm_config": {
                "masks_manifest_sha256": manifest_sha if proteome else None,
                "numpy_version": "2.4.4",
                "nested": {"torch_version": "2.11.0"},
                "package_version": "10.2.0",
            },
        }
        (predictions / f"{arm}.meta.json").write_text(
            json.dumps(store_meta), encoding="utf-8"
        )
        log = logs / f"{arm}.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "Task\n=====\nRun (UTC)        : 2026-11-28T00:00:00+00:00\n"
            f"Git SHA (HEAD)   : {'1' * 40}\nData fingerprint : {fingerprint}\n",
            encoding="utf-8",
        )
        stores.append(
            {
                "arm": arm,
                "machine": "PC",
                "device": "cpu",
                "proteome": proteome,
                "log": str(log),
            }
        )
    _write(tables / "result.csv", b"x,y\n1,2\n")
    _write(tables / "fits.csv", b"seconds\n1.0\n")
    for i in range(2):
        _write(data / "interim" / "stability" / f"u{i}.npz", f"unit {i}".encode())

    return OmegaConf.create(
        {
            "seed": 42,
            "paths": {
                "root": str(root),
                "external": str(ext),
                "processed": str(data / "processed"),
                "interim": str(data / "interim"),
                "tables": str(tables),
                "logs": str(logs),
            },
            "splits": {"repeated": {"sha256": [split1, split2]}},
            "data": {
                "outputs": {
                    "cv_splits_pkl": str(data / "processed" / "cv_splits.pkl"),
                    "cv_splits_rep_pkl": str(
                        data / "processed" / "cv_splits_rep{rep}.pkl"
                    ),
                    "somascan_log2_parquet": str(
                        data / "interim" / "somascan_log2.parquet"
                    ),
                    "batch_metadata_parquet": str(
                        data / "interim" / "batch_metadata.parquet"
                    ),
                    "predictions_dir": str(predictions),
                    "fold_tables_dir": str(tables / "folds"),
                    "nested_cv_checkpoint_dir": str(data / "interim" / "ckpt"),
                }
            },
            "reproducibility": {
                "mode": "record",
                "check_data_fingerprint": True,
                "adni": {
                    "dir": str(root / "adni"),
                    "alias": "$ADNI_DATA_DIR",
                    "files": ["A.csv", "B.pdf"],
                },
                "tabpfn": {
                    "dir": str(ext / "tabpfn_weights"),
                    "alias": "$TABPFN_MODEL_CACHE_DIR",
                    "config": str(configs / "model" / "tabpfn.yaml"),
                },
                "external": [str(ext / "pathways" / "k.gmt")],
                "aptamer": {
                    "config": str(configs / "aptamer_reliability.yaml"),
                    "dir": str(ext / "aptamer_reliability"),
                },
                "interim": [str(data / "interim" / "cohort.parquet")],
                "processed": [str(data / "processed" / "pathway_mask.npz")],
                "masks": {
                    "dir": str(masks),
                    "manifest_pinned_by": ["arm_p"],
                    "files": ["expert_tau1.npz"],
                },
                "reliable_list": {
                    "path": str(
                        data / "processed" / "aptamer_reliability" / "reliable.txt"
                    ),
                    "sha256": reliable,
                    "source": "prereg",
                },
                "coexp_dir": str(coexp),
                "fold_cache_dir": str(data / "interim" / "folds"),
                "stores": stores,
                "results": [str(tables / "result.csv"), str(tables / "fits.csv")],
                "not_byte_stable": {"fits.csv": "has a seconds column"},
                "collections": [
                    {
                        "path": str(data / "interim" / "stability"),
                        "pattern": "*.npz",
                        "note": "checkpoints",
                    }
                ],
                "latex_table": [
                    {
                        "section": "Datos",
                        "rows": [
                            {"path": "$ADNI_DATA_DIR/A.csv", "label": "ADNIMERGE"},
                            {"path": "data/processed/masks/expert_tau1.npz"},
                            {"path": "fingerprint:fold_inputs", "label": "Entrada"},
                        ],
                    },
                    {
                        "section": "Predicciones",
                        "rows": [
                            {"path": "data/interim/folds/**/*.parquet", "label": "M"},
                            {"path": "data/processed/predictions/arm_p.parquet"},
                        ],
                    },
                ],
                "outputs": {
                    "hashes": str(tables / "reproducibility_hashes.csv"),
                    "stores": str(tables / "reproducibility_stores.csv"),
                    "tex": str(tables / "reproducibility_hashes.tex"),
                    "log": str(logs / "reproducibility.txt"),
                    "verify_log": str(logs / "reproducibility_verify.txt"),
                },
            },
        }
    )


def _fake_loader(proteome_fp: str = FP_PROTEOME) -> Any:
    calls: list[bool] = []

    def load(cfg: object, *, with_proteomics: bool) -> SimpleNamespace:
        calls.append(with_proteomics)
        return SimpleNamespace(
            fingerprint=proteome_fp if with_proteomics else FP_CLINICAL
        )

    load.calls = calls  # type: ignore[attr-defined]
    return load


def test_record_script_on_synthetic_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    root = tmp_path / "project"
    cfg = _project(root)
    loader = _fake_loader()
    monkeypatch.setattr(script, "load_cohort_data", loader)
    out = cfg.reproducibility.outputs

    result = script.run_record(cfg)
    assert loader.calls == [False, True]
    table = pd.read_csv(out.hashes, dtype=str, keep_default_na=False)
    assert tuple(table.columns) == RECORD_COLUMNS
    assert not result.failed()
    status = dict(zip(table["path"], table["status"], strict=True))
    assert status["$ADNI_DATA_DIR/A.csv"] == "unpinned"
    assert status["$TABPFN_MODEL_CACHE_DIR/w1.safetensors"] == "match"
    assert "$TABPFN_MODEL_CACHE_DIR/w3.ckpt" not in status  # unpinned weights
    assert status["data/external/aptamer_reliability/w.xlsx"] == "match"
    assert status["data/processed/cv_splits_rep2.pkl"] == "match"
    assert status["data/processed/masks/manifest.csv"] == "match"  # store's pin
    assert status["data/processed/masks/expert_tau1.npz"] == "match"
    assert status["data/processed/masks/*"] == "match"
    assert status["data/interim/coexp/*.npz"] == "match"
    assert status["data/interim/folds/**/*.parquet"] == "match"
    assert status["data/processed/predictions/inner/arm_p.parquet"] == "match"
    assert status["reports/tables/folds/arm_c.csv"] == "match"
    for name in ("fold_inputs", "cohort_clinical", "cohort_proteome"):
        assert status[f"fingerprint:{name}"] == "match"
    fits = table.set_index("path").loc["reports/tables/fits.csv", "note"]
    assert "other bytes" in fits
    collection = table.set_index("path").loc["data/interim/stability/*.npz"]
    assert collection["n_files"] == "2" and collection["status"] == "unpinned"

    stores = pd.read_csv(out.stores, keep_default_na=False)
    row = stores.set_index("arm").loc["arm_p"]
    assert row["head_at_run"] == "1" * 40 and row["files_match"]
    assert row["versions"] == "numpy 2.4.4; tabpfn 10.2.0; torch 2.11.0"
    assert (
        row["seeds"] == "0 1" and stores.set_index("arm").loc["arm_c", "seeds"] == "-"
    )

    tex = Path(out.tex).read_text(encoding="utf-8")
    assert r"\texttt{arm\_p}" in tex and r"\texttt{expert\_tau1}" in tex
    assert tex.count(r"\multicolumn{2}") == 2
    fold_input = table.set_index("path").loc["fingerprint:fold_inputs", "sha256"]
    assert fold_input in tex
    for path in (out.hashes, out.stores, out.tex, out.log):
        text = Path(path).read_text(encoding="utf-8")
        assert str(root) not in text and root.as_posix() not in text

    # Deterministic, and verify agrees with the written record.
    before = {k: Path(out[k]).read_bytes() for k in ("hashes", "stores", "tex")}
    script.run_record(cfg)
    assert {k: Path(out[k]).read_bytes() for k in before} == before
    comparison = script.run_verify(cfg)
    assert not comparison["mismatch"] and not comparison["missing"]
    assert not comparison["extra"] and len(comparison["match"]) == len(table)

    # A changed store file: verify says so, record refuses and keeps the CSV.
    inner = root / "data" / "processed" / "predictions" / "inner" / "arm_p.parquet"
    original = inner.read_bytes()
    inner.write_bytes(b"changed")
    comparison = script.run_verify(cfg)
    assert comparison["mismatch"] == ["data/processed/predictions/inner/arm_p.parquet"]
    with pytest.raises(RuntimeError, match="do not match"):
        script.run_record(cfg)
    assert Path(out.hashes).read_bytes() == before["hashes"]
    log = Path(out.log).read_text(encoding="utf-8")
    assert "mismatch: data/processed/predictions/inner/arm_p.parquet" in log
    inner.write_bytes(original)

    # Fold-cache metadata from other inputs: both records fail.
    meta_path = (
        root / "data" / "interim" / "folds" / "rep1" / "outer0" / "zscore_meta.json"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(
        json.dumps({**meta, "input_sha256": "f" * 64}), encoding="utf-8"
    )
    result = script.build_record(cfg)
    failed = {r.path for r in result.failed()}
    assert failed == {"data/interim/folds/**/*.parquet", "fingerprint:fold_inputs"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # The current data give another fingerprint than the stores recorded.
    monkeypatch.setattr(script, "load_cohort_data", _fake_loader("d" * 64))
    failed = {r.path for r in script.build_record(cfg).failed()}
    assert failed == {"fingerprint:cohort_proteome"}

    # Without reloading the data, the stores' own value is kept, unpinned.
    no_data = OmegaConf.merge(
        cfg, {"reproducibility": {"check_data_fingerprint": False}}
    )
    records = {r.path: r for r in script.build_record(no_data).records}
    rec = records["fingerprint:cohort_proteome"]
    assert (rec.sha256, rec.status) == (FP_PROTEOME, "unpinned")


def test_pins_and_log_header(tmp_path: Path) -> None:
    script = _script()
    good = tmp_path / "t.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "seed": "${seed}",
                "models": {"a": {"file": "x", "sha256": "1" * 64}},
                "regressors": {"b": {"file": "x", "sha256": "1" * 64}},
            }
        ),
        good,
    )
    assert script.tabpfn_pins(good) == {"x": "1" * 64}
    bad = tmp_path / "bad.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "models": {"a": {"file": "x", "sha256": "1" * 64}},
                "regressors": {"b": {"file": "x", "sha256": "2" * 64}},
            }
        ),
        bad,
    )
    with pytest.raises(ValueError, match="two hashes"):
        script.tabpfn_pins(bad)

    log = tmp_path / "run.txt"
    log.write_text(
        "Run (UTC)        : 2026-12-01T01:04:59+00:00\n"
        f"Git SHA (HEAD)   : {'a' * 40}\nData fingerprint : {'b' * 64}\n",
        encoding="utf-8",
    )
    assert script.read_log_header(log) == {
        "head": "a" * 40,
        "run_utc": "2026-12-01T01:04:59+00:00",
        "fingerprint": "b" * 64,
    }
    assert script.read_log_header(tmp_path / "absent.txt") == {}


# -----------------------------------------------------------------------------
# The record written on the real project.
# -----------------------------------------------------------------------------


def test_real_reproducibility_record() -> None:
    hashes = ROOT / "reports" / "tables" / "reproducibility_hashes.csv"
    stores_csv = ROOT / "reports" / "tables" / "reproducibility_stores.csv"
    if not hashes.is_file() or not stores_csv.is_file():
        pytest.skip("The reproducibility record has not been written here.")
    table = pd.read_csv(hashes, dtype=str, keep_default_na=False)
    assert set(table["status"]) <= {"match", "unpinned"}
    by_path = table.set_index("path")
    base = OmegaConf.load(ROOT / "configs" / "base.yaml")
    split_paths = ["data/processed/cv_splits.pkl"] + [
        f"data/processed/cv_splits_rep{r}.pkl" for r in range(2, 6)
    ]
    for path, pin in zip(split_paths, base.splits.repeated.sha256, strict=True):
        assert by_path.loc[path, "sha256"] == pin
        assert by_path.loc[path, "status"] == "match"
    fingerprints = by_path[by_path["kind"] == "fingerprint"]
    assert set(fingerprints["status"]) == {"match"}
    stores = pd.read_csv(stores_csv, keep_default_na=False)
    config = OmegaConf.load(ROOT / "configs" / "reproducibility.yaml")
    n_stores = len(config.reproducibility.stores)  # 11 arms + 2 variants (Δ_bio⊥)
    assert len(stores) == n_stores and stores["files_match"].all()
    for proteome, path in ((True, "cohort_proteome"), (False, "cohort_clinical")):
        values = set(stores.loc[stores["proteome"] == proteome, "data_fingerprint"])
        assert values == {by_path.loc[f"fingerprint:{path}", "sha256"]}
    collections = by_path[by_path["kind"] == "collection"]
    pinned = collections[collections["pin_source"] != ""]
    assert set(pinned["status"]) == {"match"}
