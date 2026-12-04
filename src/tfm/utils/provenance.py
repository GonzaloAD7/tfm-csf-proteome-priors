"""File fingerprints for the reproducibility record.

Pure helpers that hash files and folders and check each hash against its
*pin*: a value written in a config, a manifest that lists the sha256 of every
member of a folder, or the metadata that the nested-CV runner writes next to
each prediction store. Only bytes and file sizes are read, never a data
value, so the helpers are safe on participant-level files (no participant
value leaves them): a sha256 reveals nothing about what the file holds.

A *collection* is a set of files summarised by one digest: the sha256 of the
UTF-8 text made of one line ``"<sha256>  <path>\\n"`` per member, sorted by
path (the paths are POSIX and relative to the repository root). It is the
digest of what ``sha256sum`` prints for the members listed in path order, so
on Linux, from the repository root::

    find <folder> -type f -name '<pattern>' -print0 | LC_ALL=C sort -z \\
        | xargs -0 sha256sum | sha256sum

gives the same value (``shasum -a 256`` instead of ``sha256sum`` on macOS).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

#: Status of a record: equal to its pin, without a pin, different, absent.
STATUSES: Final[tuple[str, ...]] = ("match", "unpinned", "mismatch", "missing")
#: Kinds of record: one file, a set of files, or a fingerprint derived from
#: files or data (no file of its own).
KINDS: Final[tuple[str, ...]] = ("file", "collection", "fingerprint")
#: Columns of the record table, in order.
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "path",
    "kind",
    "n_files",
    "n_bytes",
    "sha256",
    "pin_source",
    "status",
    "note",
)
_CHUNK: Final[int] = 1 << 20
_HEX = frozenset("0123456789abcdef")


def sha256_file(path: str | Path) -> str:
    """sha256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: object) -> bool:
    """True for a 64-character lowercase hexadecimal string."""
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def posix_relative(path: str | Path, root: str | Path) -> str:
    """POSIX path of ``path`` relative to ``root``.

    Raises:
        ValueError: If ``path`` is not inside ``root``.
    """
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def collection_digest(entries: Mapping[str, str]) -> str:
    """Digest of a set of files (module docstring).

    Args:
        entries: ``{posix path: sha256}`` of the members.

    Raises:
        ValueError: If the set is empty, a path is not POSIX-like or a value is
            not a sha256.
    """
    if not entries:
        raise ValueError("A collection needs at least one file.")
    lines = []
    for path in sorted(entries):
        sha = entries[path]
        if "\\" in path or "\n" in path:
            raise ValueError(f"{path!r} is not a POSIX path.")
        if not is_sha256(sha):
            raise ValueError(f"{path!r}: {sha!r} is not a sha256.")
        lines.append(f"{sha}  {path}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def status_of(actual: str | None, pin: str | None) -> str:
    """``missing`` if ``actual`` is None, ``unpinned`` without a pin, else the
    comparison (``match`` or ``mismatch``)."""
    if actual is None:
        return "missing"
    if not pin:
        return "unpinned"
    return "match" if actual == pin else "mismatch"


@dataclass(frozen=True)
class Record:
    """One row of the record table.

    Attributes:
        group: Group of the artifact (``adni_raw``, ``stores`` …).
        path: Logical path: POSIX and relative to the repository root, or
            ``$VARIABLE/<name>`` for a folder that an environment variable
            places (the ADNI files, the TabPFN weights), so that the row is
            the same on every machine.
        kind: One of :data:`KINDS`.
        n_files: 1 for a file; members of a collection; 0 for a fingerprint.
        n_bytes: Size in bytes (sum over the members of a collection).
        sha256: Hash of the file, digest of the collection, or the
            fingerprint; empty if missing.
        pin_source: Where the expected value comes from, or empty.
        status: One of :data:`STATUSES`.
        note: Short remark (members checked, not reproducible byte for
            byte …), or empty.
    """

    group: str
    path: str
    kind: str
    n_files: int
    n_bytes: int
    sha256: str
    pin_source: str
    status: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}.")
        if self.status not in STATUSES:
            raise ValueError(f"Unknown status {self.status!r}.")

    def as_row(self) -> dict[str, Any]:
        """The record as a dict with the columns of :data:`RECORD_COLUMNS`."""
        return asdict(self)


def file_record(
    group: str,
    path: Path,
    logical: str,
    *,
    pin: str | None = None,
    pin_source: str = "",
    note: str = "",
) -> Record:
    """Hash one file and compare it with its pin (``missing`` if absent)."""
    if pin is not None and not is_sha256(pin):
        raise ValueError(f"{logical}: pin {pin!r} is not a sha256.")
    if not path.is_file():
        return Record(group, logical, "file", 0, 0, "", pin_source, "missing", note)
    actual = sha256_file(path)
    return Record(
        group,
        logical,
        "file",
        1,
        path.stat().st_size,
        actual,
        pin_source if pin else "",
        status_of(actual, pin),
        note,
    )


@dataclass(frozen=True)
class MemberCheck:
    """Members of a collection checked against the hashes listed for them.

    Attributes:
        hashes: ``{posix path: sha256}`` of the members found on disk.
        n_bytes: Their total size.
        n_listed: Members the pin source lists.
        mismatched: Listed members whose hash differs.
        missing: Listed members not on disk.
        unlisted: Members on disk that the pin source does not list.
    """

    hashes: dict[str, str]
    n_bytes: int
    n_listed: int
    mismatched: tuple[str, ...] = field(default_factory=tuple)
    missing: tuple[str, ...] = field(default_factory=tuple)
    unlisted: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """Every listed member is present with its hash, and none is extra."""
        return not (self.mismatched or self.missing or self.unlisted)

    def note(self, what: str) -> str:
        """One line for the record's ``note`` column."""
        if self.ok:
            return f"{self.n_listed} of {self.n_listed} members match {what}"
        parts = [f"{len(self.mismatched)} differ", f"{len(self.missing)} missing"]
        parts.append(f"{len(self.unlisted)} not listed")
        return f"against {what}: " + ", ".join(parts)


def check_members(
    root: Path, expected: Mapping[str, str], found: Iterable[Path]
) -> MemberCheck:
    """Hash the files in ``found`` and compare them with ``expected``.

    Args:
        root: Repository root (the paths are made relative to it).
        expected: ``{posix path relative to root: sha256}`` from the pin source.
        found: The member files on disk.
    """
    hashes: dict[str, str] = {}
    n_bytes = 0
    for path in found:
        rel = posix_relative(path, root)
        hashes[rel] = sha256_file(path)
        n_bytes += path.stat().st_size
    mismatched = tuple(
        sorted(p for p, sha in expected.items() if p in hashes and hashes[p] != sha)
    )
    missing = tuple(sorted(p for p in expected if p not in hashes))
    unlisted = tuple(sorted(p for p in hashes if p not in expected))
    return MemberCheck(hashes, n_bytes, len(expected), mismatched, missing, unlisted)


def collection_record(
    group: str, logical: str, check: MemberCheck, *, pin_source: str, what: str
) -> Record:
    """Record of a collection whose members were checked with
    :func:`check_members` (``match`` only if :attr:`MemberCheck.ok`)."""
    if not check.hashes:
        return Record(group, logical, "collection", 0, 0, "", pin_source, "missing")
    status = "match" if check.ok else "mismatch"
    return Record(
        group,
        logical,
        "collection",
        len(check.hashes),
        check.n_bytes,
        collection_digest(check.hashes),
        pin_source,
        status,
        check.note(what),
    )


def unpinned_collection(
    group: str, logical: str, root: Path, files: Iterable[Path], *, note: str = ""
) -> Record:
    """Record of a collection without pins: only its digest."""
    hashes: dict[str, str] = {}
    n_bytes = 0
    for path in files:
        hashes[posix_relative(path, root)] = sha256_file(path)
        n_bytes += path.stat().st_size
    if not hashes:
        return Record(group, logical, "collection", 0, 0, "", "", "missing", note)
    return Record(
        group,
        logical,
        "collection",
        len(hashes),
        n_bytes,
        collection_digest(hashes),
        "",
        "unpinned",
        note,
    )


def compare_records(
    recorded: Iterable[Mapping[str, Any]], current: Iterable[Record]
) -> dict[str, list[str]]:
    """Compare a written record with a fresh one, by logical path.

    Returns:
        ``{"match": [...], "mismatch": [...], "missing": [...], "extra": [...]}``:
        paths whose hash is equal, different, absent now (or recorded empty),
        and present now but not in the written record.
    """
    old = {str(r["path"]): str(r["sha256"]) for r in recorded}
    new = {r.path: r.sha256 for r in current}
    out: dict[str, list[str]] = {
        "match": [],
        "mismatch": [],
        "missing": [],
        "extra": [],
    }
    for path, sha in old.items():
        now = new.get(path, "")
        if not now or not sha:
            out["missing"].append(path)
        elif now == sha:
            out["match"].append(path)
        else:
            out["mismatch"].append(path)
    out["extra"] = sorted(p for p in new if p not in old)
    return out
