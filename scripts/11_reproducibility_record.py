"""Reproducibility record: the hash of every artifact, checked.

Hashes the artifacts that the thesis rests on and checks each one against the
pin it already has somewhere in the repository:

* the five ADNI files (no earlier pin: this record is the first) and the
  external sources: the pathway databases, and the supplement of Puerta et
  al. (2025), pinned in ``configs/aptamer_reliability.yaml``;
* the TabPFN weights, pinned in ``configs/model/tabpfn.yaml``;
* the interim tables (cohort, covariates, proteome, plates, outcomes), and
  the input fingerprint of the fold pipeline that two of them give
  (``sha256("log2=…;batch=…")``, :mod:`tfm.data.fold_pipeline`);
* the splits (pinned in ``configs/base.yaml``), the 1,096 mask files (against
  their ``manifest.csv``, whose own sha256 the pathway arms recorded), the
  reliable-aptamer list (its preregistered sha256, in the config);
* the co-expression masks (against their manifest) and the fold cache (each
  matrix against the sha256 in its metadata, whose input fingerprint must be
  the one the interim files give now);
* the eleven prediction stores (each file against the store's
  ``.meta.json``), with each store's data fingerprint, configuration hash,
  library versions, and the commit and time of its run read from its log;
* the result tables and the checkpoints of the representation arms, the
  stability analysis and the TabPFN importance.

With ``check_data_fingerprint`` it also reloads the cohort as the runner does
(:func:`tfm.training.nested_cv.load_cohort_data`) and checks that the current
interim files give the data fingerprints that the stores recorded, with and
without the proteome.

``mode=record`` writes ``reports/tables/reproducibility_hashes.csv`` (one row
per file, collection or fingerprint), ``reproducibility_stores.csv`` (one row
per store), ``reproducibility_hashes.tex`` (a LaTeX table of the main hashes,
kept for reference) and the log; it refuses to write the
tables if any check fails, and a rerun gives byte-identical tables.
``mode=verify`` recomputes everything and compares it
with the written CSV (on another machine, on a copy, or later), writes only a
log, and exits with status 1 if anything differs or is missing.

Only bytes, sizes and fingerprints are read and written: no data value and no
RID.

Usage::

    python scripts/11_reproducibility_record.py
    python scripts/11_reproducibility_record.py reproducibility.mode=verify
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from tfm.data.fold_pipeline import PIPELINE_VERSION
from tfm.training.nested_cv import PredictionStore, load_cohort_data, store_from_config
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.provenance import (
    RECORD_COLUMNS,
    Record,
    check_members,
    collection_record,
    compare_records,
    file_record,
    is_sha256,
    posix_relative,
    sha256_file,
    unpinned_collection,
)
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: Columns of ``reproducibility_stores.csv``.
STORE_COLUMNS: tuple[str, ...] = (
    "arm",
    "machine",
    "device",
    "proteome",
    "head_at_run",
    "run_utc",
    "data_fingerprint",
    "arm_config_sha256",
    "runner_version",
    "seeds",
    "versions",
    "n_files",
    "files_match",
)
_HEAD_RE = re.compile(r"Git SHA \(HEAD\)\s*:\s*([0-9a-f]{40})")
_RUN_RE = re.compile(r"Run \(UTC\)\s*:\s*(\S+)")
_FINGERPRINT_RE = re.compile(r"Data fingerprint\s*:\s*([0-9a-f]{64})")
_FAILED = ("mismatch", "missing")


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with LF line endings (identical on every platform)."""
    ensure_dir(path.parent)
    path.write_bytes(text.encode("utf-8"))


def _paths(values: Iterable[Any]) -> list[Path]:
    return [Path(str(v)) for v in values]


def _raw_yaml(path: Path) -> dict[str, Any]:
    """A YAML file as a dict, interpolations left unresolved (the pins are
    plain strings; other keys may point at a config this one does not hold)."""
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping.")
    return {str(k): v for k, v in data.items()}


# -----------------------------------------------------------------------------
# Pins kept in other configs.
# -----------------------------------------------------------------------------


def tabpfn_pins(config_path: Path) -> dict[str, str]:
    """``{file name: sha256}`` of every weight file the TabPFN config pins
    (``models`` and ``regressors``; ``unpinned`` is left out).

    Raises:
        ValueError: If one file is pinned with two different hashes.
    """
    block = _raw_yaml(config_path)
    pins: dict[str, str] = {}
    for section in ("models", "regressors"):
        for spec in (block.get(section) or {}).values():
            name, sha = str(spec["file"]), str(spec["sha256"])
            if pins.get(name, sha) != sha:
                raise ValueError(f"{name} is pinned with two hashes in {config_path}.")
            pins[name] = sha
    return pins


def aptamer_pins(config_path: Path) -> dict[str, str]:
    """``{file name: sha256}`` of the supplement files pinned in
    ``configs/aptamer_reliability.yaml``."""
    source = _raw_yaml(config_path)["aptamer_reliability"]["source"]
    return {
        str(source[key]): str(source[f"{key}_sha256"])
        for key in ("archive", "member", "workbook")
    }


# -----------------------------------------------------------------------------
# Groups of the record.
# -----------------------------------------------------------------------------


def files_group(
    group: str,
    paths: Sequence[Path],
    root: Path,
    *,
    pins: Mapping[str, tuple[str, str]] | None = None,
    notes: Mapping[str, str] | None = None,
) -> list[Record]:
    """One record per file inside the repository.

    Args:
        pins: ``{file name: (sha256, source)}``.
        notes: ``{file name: note}``.
    """
    pins = pins or {}
    notes = notes or {}
    records = []
    for path in paths:
        sha, source = pins.get(path.name, (None, ""))
        records.append(
            file_record(
                group,
                path,
                posix_relative(path, root),
                pin=sha,
                pin_source=source,
                note=notes.get(path.name, ""),
            )
        )
    return records


def aliased_group(
    group: str,
    folder: Path,
    alias: str,
    names: Iterable[str],
    *,
    pins: Mapping[str, str] | None = None,
    pin_source: str = "",
) -> list[Record]:
    """One record per file of a folder placed by an environment variable,
    with the logical path ``<alias>/<name>``."""
    pins = pins or {}
    return [
        file_record(
            group,
            folder / name,
            f"{alias}/{name}",
            pin=pins.get(name),
            pin_source=pin_source if name in pins else "",
        )
        for name in names
    ]


def split_records(cfg: DictConfig, root: Path) -> list[Record]:
    """The five split files against ``splits.repeated.sha256``."""
    outputs = cfg.data.outputs
    pins = [str(s) for s in cfg.splits.repeated.sha256]
    paths = [Path(str(outputs.cv_splits_pkl))] + [
        Path(str(outputs.cv_splits_rep_pkl).format(rep=r))
        for r in range(2, len(pins) + 1)
    ]
    return [
        file_record(
            "splits",
            path,
            posix_relative(path, root),
            pin=pin,
            pin_source="configs/base.yaml splits.repeated.sha256",
        )
        for path, pin in zip(paths, pins, strict=True)
    ]


def manifest_records(
    group: str,
    folder: Path,
    root: Path,
    *,
    manifest_pin: str | None,
    manifest_pin_source: str,
    logical: str,
    individual: Sequence[str] = (),
) -> list[Record]:
    """The manifest of a folder and the folder's files against it.

    The manifest has the columns ``file`` (name inside the folder) and
    ``sha256``; every other file of the folder must be listed in it. The
    files named in ``individual`` also get a row of their own, pinned by the
    manifest.
    """
    manifest_path = folder / "manifest.csv"
    manifest_rec = file_record(
        group,
        manifest_path,
        posix_relative(manifest_path, root),
        pin=manifest_pin,
        pin_source=manifest_pin_source,
    )
    if manifest_rec.status == "missing":
        return [manifest_rec]
    manifest = pd.read_csv(manifest_path)
    listed = {
        str(name): str(sha)
        for name, sha in zip(manifest["file"], manifest["sha256"], strict=True)
    }
    expected = {
        posix_relative(folder / name, root): sha for name, sha in listed.items()
    }
    members = sorted(
        p for p in folder.iterdir() if p.is_file() and p.name != "manifest.csv"
    )
    check = check_members(root, expected, members)
    records = [manifest_rec]
    for name in individual:
        if name not in listed:
            raise ValueError(f"{name} is not listed in {manifest_rec.path}.")
        records.append(
            file_record(
                group,
                folder / name,
                posix_relative(folder / name, root),
                pin=listed[name],
                pin_source=manifest_rec.path,
            )
        )
    records.append(
        collection_record(
            group, logical, check, pin_source=manifest_rec.path, what="manifest.csv"
        )
    )
    return records


def masks_manifest_pin(
    store: PredictionStore, arms: Sequence[str]
) -> tuple[str | None, str]:
    """The masks manifest's sha256 recorded by these stores (they must agree).

    Raises:
        ValueError: If two stores recorded different hashes.
    """
    found: dict[str, str] = {}
    for arm in arms:
        path = store.meta_path(arm)
        if not path.is_file():
            continue
        value = json.loads(path.read_text(encoding="utf-8"))["arm_config"].get(
            "masks_manifest_sha256"
        )
        if value:
            found[arm] = str(value)
    if len(set(found.values())) > 1:
        raise ValueError(f"The stores recorded different masks manifests: {found}.")
    if not found:
        return None, ""
    return next(iter(found.values())), "store metadata (" + ", ".join(found) + ")"


def fold_input_fingerprint(log2_path: Path, batch_path: Path) -> str:
    """The fold pipeline's input fingerprint, from the two files' hashes
    (:func:`tfm.data.fold_pipeline.read_fold_inputs`)."""
    text = f"log2={sha256_file(log2_path)};batch={sha256_file(batch_path)}"
    return hashlib.sha256(text.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class FoldCacheCheck:
    """What the fold cache's metadata says about its matrices."""

    record: Record
    n_meta: int
    n_input_match: int
    n_version_match: int
    variants: tuple[str, ...]


def fold_cache_records(
    folder: Path, root: Path, input_fingerprint: str
) -> FoldCacheCheck:
    """Every cached matrix against the sha256 in its ``<variant>_meta.json``.

    The metadata files hold timings, so only the parquet matrices enter the
    digest. The collection matches only if every matrix matches, and every
    metadata file carries ``input_fingerprint`` and the current
    ``PIPELINE_VERSION``.
    """
    expected: dict[str, str] = {}
    n_input = n_version = 0
    variants: set[str] = set()
    metas = sorted(folder.rglob("*_meta.json")) if folder.is_dir() else []
    for meta_path in metas:
        variant = meta_path.name[: -len("_meta.json")]
        variants.add(variant)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n_input += meta.get("input_sha256") == input_fingerprint
        n_version += meta.get("pipeline_version") == PIPELINE_VERSION
        for side, sha in meta["files"].items():
            path = meta_path.parent / f"{variant}_{side}.parquet"
            expected[posix_relative(path, root)] = str(sha)
    members = sorted(folder.rglob("*.parquet")) if folder.is_dir() else []
    check = check_members(root, expected, members)
    record = collection_record(
        "fold_cache",
        posix_relative(folder, root) + "/**/*.parquet",
        check,
        pin_source=posix_relative(folder, root) + "/**/*_meta.json",
        what="their metadata",
    )
    if record.status == "match" and not (n_input == n_version == len(metas)):
        record = replace(
            record,
            status="mismatch",
            note=f"{record.note}; input fingerprint in {n_input} and pipeline "
            f"version {PIPELINE_VERSION} in {n_version} of {len(metas)} "
            "metadata files",
        )
    return FoldCacheCheck(
        record, len(metas), n_input, n_version, tuple(sorted(variants))
    )


def fold_input_record(value: str | None, cache: FoldCacheCheck) -> Record:
    """The fold pipeline's input fingerprint, matched against every metadata
    file of the fold cache."""
    path = "fingerprint:fold_inputs"
    if value is None:
        return Record("fingerprints", path, "fingerprint", 0, 0, "", "", "missing")
    if not cache.n_meta:
        return Record("fingerprints", path, "fingerprint", 0, 0, value, "", "unpinned")
    status = "match" if cache.n_input_match == cache.n_meta else "mismatch"
    return Record(
        "fingerprints",
        path,
        "fingerprint",
        0,
        0,
        value,
        cache.record.pin_source,
        status,
        f"in {cache.n_input_match} of {cache.n_meta} fold cache metadata files",
    )


def _store_file(store: PredictionStore, arm: str, key: str) -> Path:
    if key == "predictions":
        return store.predictions_path(arm)
    if key == "inner":
        return store.inner_path(arm)
    if key == "fold_table":
        return store.fold_table_path(arm)
    if key.startswith("artifact:"):
        return store.artifact_path(arm, key.split(":", 1)[1])
    raise ValueError(f"Unknown store file {key!r} in {arm}.meta.json.")


def _versions(config: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Library versions an arm wrote into its configuration."""
    found: dict[str, str] = {}
    for key, value in config.items():
        if isinstance(value, Mapping):
            found.update(_versions(value, f"{prefix}{key}."))
        elif key == "package_version":
            found["tabpfn"] = str(value)
        elif key.endswith("_version") and isinstance(value, str):
            found[key[: -len("_version")]] = value
    return found


def read_log_header(path: Path) -> dict[str, str]:
    """Commit, time and data fingerprint of a run, from its log header."""
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, str] = {}
    for key, pattern in (
        ("head", _HEAD_RE),
        ("run_utc", _RUN_RE),
        ("fingerprint", _FINGERPRINT_RE),
    ):
        match = pattern.search(text)
        if match:
            out[key] = match.group(1)
    return out


def store_records(
    store: PredictionStore, entry: Mapping[str, Any], root: Path
) -> tuple[list[Record], dict[str, Any]]:
    """The files of one store against its metadata, and the store's row."""
    arm = str(entry["arm"])
    meta_path = store.meta_path(arm)
    meta_rec = file_record(
        "stores", meta_path, posix_relative(meta_path, root), note="store identity"
    )
    if meta_rec.status == "missing":
        return [meta_rec], {"arm": arm, "files_match": False}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("store_name") != arm:
        raise ValueError(f"{meta_path.name} belongs to {meta.get('store_name')!r}.")
    records = [meta_rec]
    for key, sha in sorted(meta["files"].items()):
        path = _store_file(store, arm, key)
        records.append(
            file_record(
                "stores",
                path,
                posix_relative(path, root),
                pin=str(sha),
                pin_source=posix_relative(meta_path, root),
            )
        )
    identity = meta["identity"]
    header = read_log_header(Path(str(entry["log"])))
    if header.get("fingerprint") not in (None, identity["data_fingerprint"]):
        raise ValueError(
            f"The log of {arm} belongs to another run (its data fingerprint "
            "differs from the store's)."
        )
    versions = _versions(meta["arm_config"])
    row = {
        "arm": arm,
        "machine": str(entry["machine"]),
        "device": str(entry["device"]),
        "proteome": bool(entry["proteome"]),
        "head_at_run": header.get("head", ""),
        "run_utc": header.get("run_utc", ""),
        "data_fingerprint": identity["data_fingerprint"],
        "arm_config_sha256": identity.get("arm_config_sha256") or "",
        "runner_version": identity.get("runner_version"),
        "seeds": " ".join(str(s) for s in identity.get("seeds") or []) or "-",
        "versions": "; ".join(f"{k} {v}" for k, v in sorted(versions.items())),
        "n_files": len(records) - 1,
        "files_match": all(r.status == "match" for r in records[1:]),
    }
    return records, row


def cohort_fingerprint_record(
    name: str, value: str | None, recorded: Mapping[str, str]
) -> Record:
    """A data fingerprint of the cohort against the one each store recorded.

    Args:
        name: ``cohort_clinical`` or ``cohort_proteome``.
        value: The fingerprint recomputed from the current files, or ``None``
            when the data were not reloaded.
        recorded: ``{arm: data fingerprint in its metadata}``.
    """
    path = f"fingerprint:{name}"
    source = "store metadata (" + ", ".join(recorded) + ")" if recorded else ""
    if value is None:
        if len(set(recorded.values())) == 1:
            only = next(iter(recorded.values()))
            note = f"not recomputed; the same in {len(recorded)} stores"
            return Record(
                "fingerprints", path, "fingerprint", 0, 0, only, "", "unpinned", note
            )
        note = "not recomputed; the stores disagree" if recorded else "not recomputed"
        return Record(
            "fingerprints", path, "fingerprint", 0, 0, "", "", "missing", note
        )
    if not recorded:
        return Record("fingerprints", path, "fingerprint", 0, 0, value, "", "unpinned")
    bad = sorted(arm for arm, v in recorded.items() if v != value)
    note = f"recomputed from the current files; equal in {len(recorded) - len(bad)} "
    note += f"of {len(recorded)} stores"
    return Record(
        "fingerprints",
        path,
        "fingerprint",
        0,
        0,
        value,
        source,
        "mismatch" if bad else "match",
        note,
    )


# -----------------------------------------------------------------------------
# The whole record.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordSet:
    """Everything the record computed."""

    records: list[Record]
    stores: pd.DataFrame
    fold_cache: FoldCacheCheck
    fingerprints: dict[str, str]

    def table(self) -> pd.DataFrame:
        """The records as a frame with :data:`RECORD_COLUMNS`."""
        return pd.DataFrame(
            [r.as_row() for r in self.records], columns=list(RECORD_COLUMNS)
        )

    def failed(self) -> list[Record]:
        """Records that do not match their pin or are missing."""
        return [r for r in self.records if r.status in _FAILED]


def build_record(cfg: DictConfig, *, load_data: bool = True) -> RecordSet:
    """Hash and check every artifact of the config (module docstring)."""
    block = cfg.reproducibility
    root = Path(str(cfg.paths.root))
    store = store_from_config(cfg)
    records: list[Record] = []

    adni = block.adni
    records += aliased_group(
        "adni_raw", Path(str(adni.dir)), str(adni.alias), [str(n) for n in adni.files]
    )

    aptamer_config = Path(str(block.aptamer.config))
    supplement_pins = aptamer_pins(aptamer_config)
    supplement_dir = Path(str(block.aptamer.dir))
    source = posix_relative(aptamer_config, root)
    records += files_group("external", _paths(block.external), root)
    records += files_group(
        "external",
        [supplement_dir / name for name in supplement_pins],
        root,
        pins={name: (sha, source) for name, sha in supplement_pins.items()},
    )

    tabpfn = block.tabpfn
    weight_pins = tabpfn_pins(Path(str(tabpfn.config)))
    records += aliased_group(
        "tabpfn_weights",
        Path(str(tabpfn.dir)),
        str(tabpfn.alias),
        list(weight_pins),
        pins=weight_pins,
        pin_source=posix_relative(Path(str(tabpfn.config)), root),
    )

    records += files_group("interim", _paths(block.interim), root)
    outputs = cfg.data.outputs
    log2_path = Path(str(outputs.somascan_log2_parquet))
    batch_path = Path(str(outputs.batch_metadata_parquet))
    fold_input = (
        fold_input_fingerprint(log2_path, batch_path)
        if log2_path.is_file() and batch_path.is_file()
        else None
    )

    records += split_records(cfg, root)
    records += files_group("processed", _paths(block.processed), root)
    pin, pin_source = masks_manifest_pin(
        store, [str(a) for a in block.masks.manifest_pinned_by]
    )
    masks_dir = Path(str(block.masks.dir))
    records += manifest_records(
        "masks",
        masks_dir,
        root,
        manifest_pin=pin,
        manifest_pin_source=pin_source,
        logical=posix_relative(masks_dir, root) + "/*",
        individual=[str(name) for name in block.masks.files],
    )
    reliable = block.reliable_list
    reliable_path = Path(str(reliable.path))
    records.append(
        file_record(
            "processed",
            reliable_path,
            posix_relative(reliable_path, root),
            pin=str(reliable.sha256),
            pin_source=str(reliable.source),
        )
    )
    coexp_dir = Path(str(block.coexp_dir))
    records += manifest_records(
        "coexp",
        coexp_dir,
        root,
        manifest_pin=None,
        manifest_pin_source="",
        logical=posix_relative(coexp_dir, root) + "/*.npz",
    )

    fold_cache = fold_cache_records(
        Path(str(block.fold_cache_dir)), root, fold_input or ""
    )
    records.append(fold_cache.record)
    records.append(fold_input_record(fold_input, fold_cache))

    store_rows = []
    for entry in block.stores:
        entry_dict = OmegaConf.to_container(entry, resolve=True)
        assert isinstance(entry_dict, dict)
        recs, row = store_records(store, entry_dict, root)
        records += recs
        store_rows.append(row)
    stores = pd.DataFrame(store_rows, columns=list(STORE_COLUMNS))

    fingerprints: dict[str, str] = {}
    if load_data and bool(block.check_data_fingerprint):
        fingerprints["cohort_clinical"] = load_cohort_data(
            cfg, with_proteomics=False
        ).fingerprint
        fingerprints["cohort_proteome"] = load_cohort_data(
            cfg, with_proteomics=True
        ).fingerprint
    for name, proteome in (("cohort_clinical", False), ("cohort_proteome", True)):
        recorded = {
            str(r["arm"]): str(r["data_fingerprint"])
            for r in store_rows
            if bool(r.get("proteome")) is proteome and r.get("data_fingerprint")
        }
        records.append(
            cohort_fingerprint_record(name, fingerprints.get(name), recorded)
        )

    not_stable = {str(k): str(v) for k, v in block.not_byte_stable.items()}
    notes = {
        name: f"{why}: a rerun gives other bytes" for name, why in not_stable.items()
    }
    records += files_group("results", _paths(block.results), root, notes=notes)

    for spec in block.collections:
        folder = Path(str(spec.path))
        files = (
            sorted(p for p in folder.glob(str(spec.pattern)) if p.is_file())
            if folder.is_dir()
            else []
        )
        records.append(
            unpinned_collection(
                "checkpoints",
                posix_relative(folder, root) + "/" + str(spec.pattern),
                root,
                files,
                note=str(spec.note),
            )
        )
    return RecordSet(records, stores, fold_cache, fingerprints)


# -----------------------------------------------------------------------------
# Outputs.
# -----------------------------------------------------------------------------


def _tex_escape(text: str) -> str:
    for char in ("_", "&", "%", "#", "$"):
        text = text.replace(char, "\\" + char)
    return text


def latex_table_tex(records: Sequence[Record], sections: Iterable[Any]) -> str:
    """The LaTeX hash table: one row per listed path, grouped in sections.

    Raises:
        KeyError: If a listed path is not in the record.
    """
    by_path = {r.path: r for r in records}
    lines = [
        "% Generado por scripts/11_reproducibility_record.py a partir",
        "% de reports/tables/reproducibility_hashes.csv. No editar a mano.",
        r"\begin{longtable}{p{4.0cm} p{9.9cm}}",
        r"\textbf{Fichero} & \textbf{sha256} \\ \hline",
        r"\endhead",
    ]
    for section in sections:
        lines.append(rf"\multicolumn{{2}}{{l}}{{\textit{{{section['section']}}}}} \\")
        for row in section["rows"]:
            record = by_path[str(row["path"])]
            label = row.get("label")
            if not label:
                label = r"\texttt{" + _tex_escape(Path(record.path).stem) + "}"
            lines.append(rf"{label} & \texttt{{\scriptsize {record.sha256}}} \\")
    lines += [r"\hline", r"\end{longtable}", ""]
    return "\n".join(lines)


def _short(value: str, n: int = 12) -> str:
    return value[:n] + "…" if is_sha256(value) else value


def log_lines(
    result: RecordSet, *, mode: str, comparison: Mapping[str, list[str]] | None = None
) -> list[str]:
    """The log: header, counts by group and status, failures, stores."""
    table = result.table()
    lines = [
        f"Reproducibility record ({mode})",
        "=" * 72,
        f"Run (UTC)        : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD)   : {_git_sha()}",
        f"Python           : {sys.version.split()[0]} on {sys.platform}",
        f"Records          : {len(table)} "
        f"({int((table['kind'] == 'file').sum())} files, "
        f"{int((table['kind'] == 'collection').sum())} collections of "
        f"{int(table.loc[table['kind'] == 'collection', 'n_files'].sum())} files, "
        f"{int((table['kind'] == 'fingerprint').sum())} fingerprints); "
        f"{table['n_bytes'].sum() / 1e9:.2f} GB hashed",
        "",
        "By group and status",
        "-------------------",
    ]
    counts = table.groupby(["group", "status"], sort=False).size()
    for (group, status), n in counts.items():
        lines.append(f"  {group:<15} {status:<9} {n}")
    failed = result.failed()
    lines += ["", f"Failed checks: {len(failed)}"]
    for record in failed:
        lines.append(f"  {record.status}: {record.path} {record.note}".rstrip())
    fc = result.fold_cache
    lines += [
        "",
        "Fold cache",
        "----------",
        f"  {fc.record.n_files} matrices in {fc.n_meta} folds and variants "
        f"({', '.join(fc.variants) or 'none'}); {fc.record.note}",
        f"  input fingerprint in {fc.n_input_match} and pipeline version "
        f"{PIPELINE_VERSION} in {fc.n_version_match} of {fc.n_meta} metadata files",
        "",
        "Fingerprints",
        "------------",
    ]
    for record in result.records:
        if record.kind == "fingerprint":
            lines.append(
                f"  {record.path}: {record.sha256 or 'n/a'} ({record.status}"
                + (f"; {record.note}" if record.note else "")
                + ")"
            )
    lines += ["", "Stores", "------"]
    for row in result.stores.to_dict("records"):
        head = str(row.get("head_at_run") or "")[:7] or "n/a"
        lines.append(
            f"  {row['arm']:<16} {row.get('machine', '')}/{row.get('device', '')} "
            f"run {row.get('run_utc') or 'n/a'} at {head}; "
            f"data {_short(str(row.get('data_fingerprint', '')), 8)}; "
            f"{row.get('n_files', 0)} files match: {row.get('files_match')}; "
            f"{row.get('versions', '')}"
        )
    if comparison is not None:
        lines += [
            "",
            "Comparison with the written record",
            "----------------------------------",
        ]
        for key in ("match", "mismatch", "missing", "extra"):
            lines.append(f"  {key:<9} {len(comparison[key])}")
            if key != "match":
                lines += [f"    {p}" for p in comparison[key]]
    return lines


def _csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n")


def run_record(cfg: DictConfig) -> RecordSet:
    """Compute the record; write it only if every check passes."""
    block = cfg.reproducibility
    out = block.outputs
    result = build_record(cfg)
    lines = log_lines(result, mode="record")
    _write_text(Path(str(out.log)), "\n".join(lines) + "\n")
    failed = result.failed()
    if failed:
        raise RuntimeError(
            f"{len(failed)} artifacts do not match their pins or are missing; "
            f"nothing written but the log ({out.log})."
        )
    sections = OmegaConf.to_container(block.latex_table, resolve=True)
    assert isinstance(sections, list)
    tex = latex_table_tex(result.records, sections)  # before writing anything
    _write_text(Path(str(out.hashes)), _csv_text(result.table()))
    _write_text(Path(str(out.stores)), _csv_text(result.stores))
    _write_text(Path(str(out.tex)), tex)
    logger.info("Reproducibility record written: %d records.", len(result.records))
    return result


def run_verify(cfg: DictConfig) -> dict[str, list[str]]:
    """Recompute the record and compare it with the written CSV."""
    block = cfg.reproducibility
    out = block.outputs
    written = pd.read_csv(Path(str(out.hashes)), dtype=str, keep_default_na=False)
    result = build_record(cfg)
    comparison = compare_records(written.to_dict("records"), result.records)
    lines = log_lines(result, mode="verify", comparison=comparison)
    _write_text(Path(str(out.verify_log)), "\n".join(lines) + "\n")
    logger.info(
        "Verify: %d match, %d differ, %d missing, %d extra.",
        *(len(comparison[k]) for k in ("match", "mismatch", "missing", "extra")),
    )
    return comparison


@hydra.main(config_path="../configs", config_name="reproducibility", version_base=None)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    mode = str(cfg.reproducibility.mode)
    if mode == "record":
        run_record(cfg)
    elif mode == "verify":
        comparison = run_verify(cfg)
        if comparison["mismatch"] or comparison["missing"]:
            sys.exit(1)
    else:
        raise ValueError(
            f"reproducibility.mode must be 'record' or 'verify', not {mode!r}."
        )


if __name__ == "__main__":
    main()
