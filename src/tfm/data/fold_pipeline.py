"""Shared per-fold preprocessing pipeline.

Every model gets its proteome from :func:`preprocess_fold`, which chains the
transforms of :mod:`tfm.data.preprocessing` in a fixed order, each fitted on
the train RIDs of the fold and applied to the train and held-out RIDs (no
leakage):

1. reference-batch parametric ComBat (ADR-0013, ADR-0014): the largest train
   plate is the reference; a held-out plate absent from train is left
   unadjusted;
2. per-protein train median imputation (ADR-0016);
3. per-protein train z-score (``ddof=0``);
4. optionally, removal of the train first principal component (the dominant
   axis; Δ_bio⊥ of ADR-0017 and ADR-0025).

Inner folds refit the whole chain on inner-train only: :func:`iter_folds`
yields the outer and the inner train/evaluation pairs of the repeated splits
(:mod:`tfm.data.repeated_splits`), and :func:`fold_matrices` runs the pipeline
on one of them, with an optional disk cache under ``data/interim/folds/`` that
invalidates itself when the RID lists, the input files or the pipeline version
change.

The outputs are float32 (computed in float64, cast at the end), so a cache hit
returns exactly what a fresh computation returns. The fold audit holds counts,
fractions and timings only, never RIDs. Nothing here reads an outcome.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.preprocessing import (
    PC1Fit,
    apply_combat,
    apply_median_imputer,
    apply_remove_pc1,
    apply_zscore,
    fit_median_imputer,
    fit_remove_pc1,
    fit_zscore,
)
from tfm.utils.logging import get_logger

logger = get_logger(__name__)

#: Bump whenever a step of the chain changes: every cache entry then misses.
PIPELINE_VERSION: int = 1
#: dtype of every matrix the pipeline returns (and of the cached parquet files).
OUTPUT_DTYPE = np.float32
#: A held-out plate with fewer train patients than this is counted in the audit.
SMALL_PLATE_MIN_TRAIN: int = 3
#: Column of ``batch_metadata.parquet`` with the SomaScan plate of each RID.
BATCH_COLUMN: str = "plate_id"

Level = Literal["outer", "inner"]
_LEVELS: tuple[str, ...] = ("outer", "inner")
_CACHE_FORMAT: int = 1


# -----------------------------------------------------------------------------
# Data structures.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldAudit:
    """Aggregates of one run of the pipeline on one fold (no RIDs).

    "Test" is the held-out side of the fold: the outer test fold, or the inner
    validation fold when the pipeline runs on an inner split.

    Attributes:
        n_train: Train patients.
        n_test: Held-out patients.
        n_proteins: Columns of the matrices.
        ref_plate: ComBat reference plate (the largest train plate).
        ref_plate_n_train: Train patients on the reference plate.
        n_train_plates: Distinct plates among the train patients.
        n_train_plates_lt3: Train plates with fewer than
            :data:`SMALL_PLATE_MIN_TRAIN` train patients.
        n_test_plates: Distinct plates among the held-out patients.
        n_test_plate_absent: Held-out patients whose plate has no train
            patient: ComBat leaves them unadjusted (ADR-0013 #3, ADR-0014).
        n_test_plate_lt3: Held-out patients whose plate has 1 or 2 train
            patients, so its batch effect rests on very few patients.
        n_test_unadjusted: Held-out patients that ComBat returns unchanged:
            plate absent from train, or plate with a single train patient
            (whose batch effect ComBat cannot estimate and sets to identity).
        n_plates_absent: Distinct held-out plates absent from train.
        n_plates_lt3: Distinct held-out plates with 1 or 2 train patients.
        train_nan_fraction: Share of train cells imputed (NaN in the input).
        test_nan_fraction: Share of held-out cells imputed.
        n_zero_variance: Proteins with zero train variance after imputation
            (emitted as zero columns by the z-score).
        train_max_abs_mean: Largest |column mean| of the train output.
        train_max_abs_sd_dev: Largest |column sd − 1| of the train output over
            the non-constant columns (``ddof=0``). Below 1 by design when the
            PC1 is removed.
        pc1_removed: Whether step 4 ran.
        pc1_explained_variance: Share of train variance carried by the removed
            PC1, or ``None``.
        pc1_max_abs_score: Largest |score| on the removed PC1 over the train
            and held-out outputs (zero up to float32 rounding), or ``None``.
        seconds_combat: Wall time of step 1.
        seconds_impute: Wall time of step 2.
        seconds_zscore: Wall time of step 3.
        seconds_pc1: Wall time of step 4 (0 if skipped).
        seconds_total: Wall time of the whole fold, checks included.
        cache_hit: ``True`` when the matrices were read from the disk cache;
            the timings are then those of the run that filled it.
    """

    n_train: int
    n_test: int
    n_proteins: int
    ref_plate: str
    ref_plate_n_train: int
    n_train_plates: int
    n_train_plates_lt3: int
    n_test_plates: int
    n_test_plate_absent: int
    n_test_plate_lt3: int
    n_test_unadjusted: int
    n_plates_absent: int
    n_plates_lt3: int
    train_nan_fraction: float
    test_nan_fraction: float
    n_zero_variance: int
    train_max_abs_mean: float
    train_max_abs_sd_dev: float
    pc1_removed: bool
    pc1_explained_variance: float | None
    pc1_max_abs_score: float | None
    seconds_combat: float
    seconds_impute: float
    seconds_zscore: float
    seconds_pc1: float
    seconds_total: float
    cache_hit: bool = False

    def as_dict(self) -> dict[str, Any]:
        """The audit as a plain dict (JSON-serializable)."""
        return asdict(self)


@dataclass(frozen=True)
class FoldMatrices:
    """Preprocessed matrices of one fold.

    Attributes:
        X_train: Train rows in the order of ``train_rids`` (index ``RID``),
            columns in the input order, float32.
        X_test: Held-out rows in the order of ``test_rids``, same columns.
        train_rids: Train RIDs.
        test_rids: Held-out RIDs (outer test, or inner validation).
        audit: Aggregates of the run.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    train_rids: tuple[int, ...]
    test_rids: tuple[int, ...]
    audit: FoldAudit


@dataclass(frozen=True)
class FoldInputs:
    """The pipeline's inputs, loaded once per script.

    Attributes:
        X_log2: ``somascan_log2.parquet``: RID × SeqId, log2, NaN preserved.
        batch: Plate of every RID of ``X_log2`` (string, index ``RID``).
        input_sha256: Identity of the inputs for the cache key; from
            :func:`read_fold_inputs`, the sha256 of the two files' hashes.
    """

    X_log2: pd.DataFrame
    batch: pd.Series
    input_sha256: str


class FoldSpec(NamedTuple):
    """One train/evaluation pair of the repeated nested CV.

    Attributes:
        rep: Repetition (1-based).
        outer: Outer fold (0-based).
        inner: Inner fold (0-based), or ``None`` for an outer split.
        train_rids: Outer train fold, or inner train fold.
        eval_rids: Outer test fold, or inner validation fold.
    """

    rep: int
    outer: int
    inner: int | None
    train_rids: tuple[int, ...]
    eval_rids: tuple[int, ...]

    @property
    def level(self) -> Level:
        """``"outer"`` or ``"inner"``."""
        return "outer" if self.inner is None else "inner"


# -----------------------------------------------------------------------------
# Folds.
# -----------------------------------------------------------------------------


def _rid_tuple(values: Any) -> tuple[int, ...]:
    return tuple(int(r) for r in values)


def iter_folds(
    splits_by_rep: Mapping[int, Sequence[Mapping[str, Any]]], level: Level
) -> Iterator[FoldSpec]:
    """Yield every train/evaluation pair of the repeated splits at one level.

    Args:
        splits_by_rep: Repetition → outer folds, as returned by
            :func:`tfm.data.repeated_splits.load_repeated_splits`.
        level: ``"outer"`` yields ``(rep, outer, None, train_rids,
            test_rids)``; ``"inner"`` yields ``(rep, outer, inner,
            inner train_rids, inner val_rids)`` for every inner fold.

    Yields:
        :class:`FoldSpec` tuples, by repetition, outer fold and inner fold.

    Raises:
        ValueError: If ``level`` is unknown or an outer fold has a non-empty
            ``val_rids`` (tuning uses the inner folds only).
    """
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}, got {level!r}.")
    for rep in sorted(splits_by_rep):
        for fold in splits_by_rep[rep]:
            outer = int(fold["outer_fold"])
            if len(fold["val_rids"]) != 0:
                raise ValueError(
                    f"Repetition {rep}, outer fold {outer}: val_rids is not empty; "
                    "the outer train fold is train_rids alone."
                )
            if level == "outer":
                yield FoldSpec(
                    rep,
                    outer,
                    None,
                    _rid_tuple(fold["train_rids"]),
                    _rid_tuple(fold["test_rids"]),
                )
                continue
            for j, inner in enumerate(fold["inner_folds"]):
                yield FoldSpec(
                    rep,
                    outer,
                    j,
                    _rid_tuple(inner["train_rids"]),
                    _rid_tuple(inner["val_rids"]),
                )


# -----------------------------------------------------------------------------
# The pipeline.
# -----------------------------------------------------------------------------


def _check_fold_rids(
    X_log2: pd.DataFrame,
    batch: pd.Series,
    train_rids: tuple[int, ...],
    test_rids: tuple[int, ...],
) -> None:
    """Validate the RID lists against the inputs (counts only in messages)."""
    if not train_rids:
        raise ValueError("preprocess_fold: train_rids is empty.")
    for label, rids in (("train_rids", train_rids), ("test_rids", test_rids)):
        n_repeated = len(rids) - len(set(rids))
        if n_repeated:
            raise ValueError(f"preprocess_fold: {label} repeats {n_repeated} RIDs.")
    overlap = set(train_rids) & set(test_rids)
    if overlap:
        raise ValueError(
            f"preprocess_fold: {len(overlap)} RIDs are in both train and test."
        )
    wanted = set(train_rids) | set(test_rids)
    n_missing_x = len(wanted - set(X_log2.index))
    if n_missing_x:
        raise ValueError(f"preprocess_fold: {n_missing_x} RIDs are not in X_log2.")
    n_missing_b = len(wanted - set(batch.index))
    if n_missing_b:
        raise ValueError(f"preprocess_fold: {n_missing_b} RIDs have no plate.")
    if not X_log2.index.is_unique or not X_log2.columns.is_unique:
        raise ValueError("preprocess_fold: X_log2 has repeated RIDs or columns.")
    if not batch.index.is_unique:
        raise ValueError("preprocess_fold: batch has repeated RIDs.")


class _PlateCounts(TypedDict):
    ref_plate: str
    ref_plate_n_train: int
    n_train_plates: int
    n_train_plates_lt3: int
    n_test_plates: int
    n_test_plate_absent: int
    n_test_plate_lt3: int
    n_test_unadjusted: int
    n_plates_absent: int
    n_plates_lt3: int


def _plate_counts(batch_train: pd.Series, batch_test: pd.Series) -> _PlateCounts:
    """Plate audit of one fold: reference plate, absent and small plates."""
    train_counts = batch_train.value_counts()
    ref_plate = str(train_counts.idxmax())
    test_n_train = batch_test.map(train_counts).fillna(0).astype(int)
    test_plates = pd.Series(batch_test.to_numpy()).drop_duplicates()
    plate_n_train = test_plates.map(train_counts).fillna(0).astype(int)
    small = (test_n_train >= 1) & (test_n_train < SMALL_PLATE_MIN_TRAIN)
    return {
        "ref_plate": ref_plate,
        "ref_plate_n_train": int(train_counts.loc[ref_plate]),
        "n_train_plates": int(train_counts.size),
        "n_train_plates_lt3": int((train_counts < SMALL_PLATE_MIN_TRAIN).sum()),
        "n_test_plates": int(test_plates.size),
        "n_test_plate_absent": int((test_n_train == 0).sum()),
        "n_test_plate_lt3": int(small.sum()),
        "n_test_unadjusted": int((test_n_train <= 1).sum()),
        "n_plates_absent": int((plate_n_train == 0).sum()),
        "n_plates_lt3": int(
            ((plate_n_train >= 1) & (plate_n_train < SMALL_PLATE_MIN_TRAIN)).sum()
        ),
    }


def _nan_fraction(X: pd.DataFrame) -> float:
    return float(X.isna().to_numpy().mean()) if X.size else 0.0


def preprocess_fold(
    X_log2: pd.DataFrame,
    batch: pd.Series,
    train_rids: Sequence[int],
    test_rids: Sequence[int],
    *,
    remove_pc1: bool = False,
) -> FoldMatrices:
    """Run the fixed preprocessing chain on one fold.

    ComBat fitted on train and applied to both → per-protein median fitted on
    train → z-score fitted on train → optionally the train PC1 removed from
    both. Every statistic comes from the train rows; the held-out rows are
    only transformed, so changing them never changes the train output
    (``test_fold_pipeline_no_leakage``).

    Args:
        X_log2: Log2 proteome, RID × SeqId (``somascan_log2.parquet``), NaN
            allowed (ADR-0016 cells).
        batch: Plate of each RID (index ``RID``); see :func:`read_fold_inputs`.
        train_rids: Train RIDs (outer train fold, or inner train fold).
        test_rids: Held-out RIDs (outer test fold, or inner validation fold).
        remove_pc1: Also remove the train first principal component (Δ_bio⊥).

    Returns:
        :class:`FoldMatrices` with float32 matrices in the order of the RID
        lists and the fold audit.

    Raises:
        ValueError: If the RID lists are empty (train), repeated, overlapping
            or missing from the inputs, a plate is missing, or an output holds
            NaN or infinite values.
    """
    t_start = time.perf_counter()
    train = _rid_tuple(train_rids)
    test = _rid_tuple(test_rids)
    _check_fold_rids(X_log2, batch, train, test)

    X_train_raw = X_log2.loc[list(train)]
    X_test_raw = X_log2.loc[list(test)]
    batch_train = batch.loc[list(train)].astype("string")
    batch_test = batch.loc[list(test)].astype("string")
    if bool(batch_train.isna().any()) or bool(batch_test.isna().any()):
        raise ValueError("preprocess_fold: some RIDs have a missing plate id.")

    # 1. ComBat (ADR-0013, ADR-0014): fit on train, apply to both.
    t0 = time.perf_counter()
    X_train_c, X_test_c = apply_combat(
        X_train_raw, batch_train, X_test_raw, batch_test, ref_batch=None
    )
    ref_plate = str(X_train_c.attrs["combat_params"]["ref_batch"])
    # The parameter snapshot is large; pandas deep-copies attrs on every
    # derived frame, so drop it once the reference plate is read.
    X_train_c.attrs = {}
    X_test_c.attrs = {}
    t1 = time.perf_counter()

    # 2. Median imputation (ADR-0016): fit on train.
    medians = fit_median_imputer(X_train_c)
    X_train_i = apply_median_imputer(X_train_c, medians)
    X_test_i = apply_median_imputer(X_test_c, medians)
    t2 = time.perf_counter()

    # 3. z-score: fit on train.
    means, stds = fit_zscore(X_train_i)
    X_train_z = apply_zscore(X_train_i, means, stds)
    X_test_z = apply_zscore(X_test_i, means, stds)
    t3 = time.perf_counter()

    # 4. Optional removal of the train PC1 (Δ_bio⊥).
    pc1: PC1Fit | None = None
    if remove_pc1:
        pc1 = fit_remove_pc1(X_train_z)
        X_train_z = apply_remove_pc1(X_train_z, pc1)
        X_test_z = apply_remove_pc1(X_test_z, pc1)
    t4 = time.perf_counter()

    X_train_out = X_train_z.astype(OUTPUT_DTYPE)
    X_test_out = X_test_z.astype(OUTPUT_DTYPE)
    for label, frame in (("train", X_train_out), ("test", X_test_out)):
        if frame.size and not np.isfinite(frame.to_numpy()).all():
            raise ValueError(
                f"preprocess_fold: the {label} output holds NaN or infinite values."
            )

    zero_var = (stds == 0.0).to_numpy()
    train_values = X_train_out.to_numpy(dtype=np.float64)
    col_means = train_values.mean(axis=0)
    col_sds = train_values.std(axis=0)[~zero_var]
    pc1_max_score: float | None = None
    if pc1 is not None:
        v = pc1.loadings.to_numpy(dtype=np.float64)
        c = pc1.center.to_numpy(dtype=np.float64)
        scores = [
            np.abs((frame.to_numpy(dtype=np.float64) - c) @ v)
            for frame in (X_train_out, X_test_out)
            if frame.size
        ]
        pc1_max_score = float(max(s.max() for s in scores))

    audit = FoldAudit(
        n_train=len(train),
        n_test=len(test),
        n_proteins=int(X_log2.shape[1]),
        **_plate_counts(batch_train, batch_test),
        train_nan_fraction=_nan_fraction(X_train_raw),
        test_nan_fraction=_nan_fraction(X_test_raw),
        n_zero_variance=int(zero_var.sum()),
        train_max_abs_mean=float(np.max(np.abs(col_means))),
        train_max_abs_sd_dev=(
            float(np.max(np.abs(col_sds - 1.0))) if col_sds.size else 0.0
        ),
        pc1_removed=pc1 is not None,
        pc1_explained_variance=(None if pc1 is None else pc1.explained_variance_ratio),
        pc1_max_abs_score=pc1_max_score,
        seconds_combat=t1 - t0,
        seconds_impute=t2 - t1,
        seconds_zscore=t3 - t2,
        seconds_pc1=t4 - t3,
        seconds_total=time.perf_counter() - t_start,
    )
    if audit.ref_plate != ref_plate:
        raise RuntimeError(
            "preprocess_fold: ComBat's reference plate is not the largest train "
            "plate (ADR-0013 #4)."
        )
    logger.debug(
        "preprocess_fold: %d train, %d test, %d proteins, %.1f s.",
        audit.n_train,
        audit.n_test,
        audit.n_proteins,
        audit.seconds_total,
    )
    return FoldMatrices(
        X_train=X_train_out,
        X_test=X_test_out,
        train_rids=train,
        test_rids=test,
        audit=audit,
    )


# -----------------------------------------------------------------------------
# Inputs.
# -----------------------------------------------------------------------------


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_fold_inputs(log2_path: Path, batch_path: Path) -> FoldInputs:
    """Read the log2 proteome and the plates, and fingerprint both files.

    Args:
        log2_path: ``data/interim/somascan_log2.parquet``.
        batch_path: ``data/interim/batch_metadata.parquet`` (column
            :data:`BATCH_COLUMN`, index ``RID``).

    Returns:
        :class:`FoldInputs`; ``input_sha256`` is the sha256 of
        ``"log2=<sha256 of log2_path>;batch=<sha256 of batch_path>"``.

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If the plate column is missing or has missing values, the
            two files do not hold the same RIDs, or an index or the columns
            repeat.
    """
    for name, path in (("somascan_log2", log2_path), ("batch_metadata", batch_path)):
        if not Path(path).exists():
            raise FileNotFoundError(f"Input {name!r} not found at {path}.")
    X_log2 = pd.read_parquet(log2_path)
    batch_frame = pd.read_parquet(batch_path)
    if BATCH_COLUMN not in batch_frame.columns:
        raise ValueError(f"{Path(batch_path).name} lacks the {BATCH_COLUMN!r} column.")
    batch = batch_frame[BATCH_COLUMN].astype("string")
    batch.index = batch_frame.index.astype(int)
    batch.index.name = "RID"
    if bool(batch.isna().any()):
        raise ValueError(f"{int(batch.isna().sum())} RIDs have no plate id.")
    if not X_log2.index.is_unique or not X_log2.columns.is_unique:
        raise ValueError("somascan_log2 has repeated RIDs or columns.")
    if not batch.index.is_unique:
        raise ValueError("batch_metadata has repeated RIDs.")
    if set(X_log2.index) != set(batch.index):
        raise ValueError(
            f"somascan_log2 and batch_metadata differ in "
            f"{len(set(X_log2.index) ^ set(batch.index))} RIDs."
        )
    fingerprint = (
        f"log2={file_sha256(Path(log2_path))};batch={file_sha256(Path(batch_path))}"
    )
    return FoldInputs(
        X_log2=X_log2,
        batch=batch,
        input_sha256=hashlib.sha256(fingerprint.encode("ascii")).hexdigest(),
    )


def load_fold_inputs(cfg: DictConfig) -> FoldInputs:
    """:func:`read_fold_inputs` with the paths of a config (base + data: adni)."""
    outputs = cfg.data.outputs
    return read_fold_inputs(
        Path(str(outputs.somascan_log2_parquet)),
        Path(str(outputs.batch_metadata_parquet)),
    )


def fold_cache_root(cfg: DictConfig) -> Path:
    """Root of the fold cache (``data.outputs.fold_cache_dir``)."""
    return Path(str(cfg.data.outputs.fold_cache_dir))


# -----------------------------------------------------------------------------
# Disk cache.
# -----------------------------------------------------------------------------


def fold_cache_dir(root: Path, rep: int, outer: int, inner: int | None = None) -> Path:
    """``root/rep{rep}/outer{outer}[/inner{inner}]``."""
    path = Path(root) / f"rep{int(rep)}" / f"outer{int(outer)}"
    return path if inner is None else path / f"inner{int(inner)}"


def _rids_sha256(train_rids: Sequence[int], test_rids: Sequence[int]) -> str:
    payload = json.dumps(
        {"train": [int(r) for r in train_rids], "test": [int(r) for r in test_rids]},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def fold_cache_key(
    train_rids: Sequence[int],
    test_rids: Sequence[int],
    input_sha256: str,
    *,
    remove_pc1: bool,
) -> str:
    """Key of a cache entry: RID lists, inputs, variant and pipeline version."""
    payload = json.dumps(
        {
            "pipeline_version": PIPELINE_VERSION,
            "dtype": np.dtype(OUTPUT_DTYPE).name,
            "input_sha256": input_sha256,
            "rids_sha256": _rids_sha256(train_rids, test_rids),
            "remove_pc1": bool(remove_pc1),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _variant(remove_pc1: bool) -> str:
    return "zscore_nopc1" if remove_pc1 else "zscore"


def _cache_paths(cache_dir: Path, remove_pc1: bool) -> dict[str, Path]:
    variant = _variant(remove_pc1)
    return {
        "train": cache_dir / f"{variant}_train.parquet",
        "test": cache_dir / f"{variant}_test.parquet",
        "meta": cache_dir / f"{variant}_meta.json",
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> str:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(tmp, engine="pyarrow", index=True)
    digest = file_sha256(tmp)
    os.replace(tmp, path)
    return digest


def _read_cache(
    paths: Mapping[str, Path],
    key: str,
    train: tuple[int, ...],
    test: tuple[int, ...],
    columns: pd.Index,
) -> FoldMatrices | None:
    """Return the cached fold, or ``None`` (with the reason logged) if stale."""
    if not paths["meta"].exists():
        return None
    try:
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if meta.get("cache_format") != _CACHE_FORMAT or meta.get("key") != key:
            logger.info(
                "Fold cache %s: key changed, recomputing.", paths["meta"].parent
            )
            return None
        frames: dict[str, pd.DataFrame] = {}
        for side in ("train", "test"):
            path = paths[side]
            if not path.exists() or file_sha256(path) != meta["files"][side]:
                logger.info("Fold cache %s: %s file changed, recomputing.", path, side)
                return None
            frames[side] = pd.read_parquet(path, engine="pyarrow")
        audit = replace(FoldAudit(**meta["audit"]), cache_hit=True)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logger.info(
            "Fold cache %s unreadable (%s), recomputing.",
            paths["meta"].parent,
            type(exc).__name__,
        )
        return None
    for side, rids in (("train", train), ("test", test)):
        frame = frames[side]
        if (
            tuple(int(r) for r in frame.index) != rids
            or not frame.columns.equals(columns)
            or any(dt != np.dtype(OUTPUT_DTYPE) for dt in frame.dtypes)
        ):
            logger.info(
                "Fold cache %s: %s matrix does not match, recomputing.",
                paths["meta"].parent,
                side,
            )
            return None
    return FoldMatrices(
        X_train=frames["train"],
        X_test=frames["test"],
        train_rids=train,
        test_rids=test,
        audit=audit,
    )


def preprocess_fold_cached(
    inputs: FoldInputs,
    train_rids: Sequence[int],
    test_rids: Sequence[int],
    *,
    cache_dir: Path,
    remove_pc1: bool = False,
) -> FoldMatrices:
    """:func:`preprocess_fold` with a float32 parquet cache in ``cache_dir``.

    The entry is keyed by :func:`fold_cache_key` (the sha256 of the RID lists,
    ``inputs.input_sha256``, the variant and :data:`PIPELINE_VERSION`) and its
    files are checked against the sha256 recorded when they were written. Any
    mismatch, missing or unreadable file recomputes the fold and overwrites
    the entry, so the cache invalidates itself. The metadata file is written
    last, so an interrupted write is never read as valid. A hit returns the
    same values as a fresh run (both are float32), with ``audit.cache_hit``.

    Args:
        inputs: Inputs and their fingerprint (:func:`load_fold_inputs`).
        train_rids: Train RIDs.
        test_rids: Held-out RIDs.
        cache_dir: Directory of this fold (:func:`fold_cache_dir`).
        remove_pc1: Variant; each variant has its own files in ``cache_dir``.

    Returns:
        The fold's :class:`FoldMatrices`.
    """
    train = _rid_tuple(train_rids)
    test = _rid_tuple(test_rids)
    key = fold_cache_key(train, test, inputs.input_sha256, remove_pc1=remove_pc1)
    paths = _cache_paths(Path(cache_dir), remove_pc1)
    cached = _read_cache(paths, key, train, test, inputs.X_log2.columns)
    if cached is not None:
        return cached

    result = preprocess_fold(
        inputs.X_log2, inputs.batch, train, test, remove_pc1=remove_pc1
    )
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    files = {
        "train": _write_parquet_atomic(result.X_train, paths["train"]),
        "test": _write_parquet_atomic(result.X_test, paths["test"]),
    }
    meta = {
        "cache_format": _CACHE_FORMAT,
        "key": key,
        "pipeline_version": PIPELINE_VERSION,
        "input_sha256": inputs.input_sha256,
        "rids_sha256": _rids_sha256(train, test),
        "remove_pc1": bool(remove_pc1),
        "dtype": np.dtype(OUTPUT_DTYPE).name,
        "files": files,
        "audit": result.audit.as_dict(),
    }
    _atomic_write_bytes(
        paths["meta"], json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")
    )
    return result


def fold_matrices(
    inputs: FoldInputs,
    spec: FoldSpec,
    *,
    remove_pc1: bool = False,
    cache_root: Path | None = None,
) -> FoldMatrices:
    """Preprocess one :class:`FoldSpec`, through the cache if ``cache_root``.

    The entry point for the models: ``for spec in iter_folds(splits,
    level): fm = fold_matrices(inputs, spec, cache_root=...)``. With or
    without the cache the matrices are identical.

    Args:
        inputs: :func:`load_fold_inputs` output.
        spec: The fold (from :func:`iter_folds`).
        remove_pc1: Also remove the train PC1 (Δ_bio⊥).
        cache_root: Cache root (:func:`fold_cache_root`), or ``None`` to
            compute without touching the disk.

    Returns:
        The fold's :class:`FoldMatrices` (``X_test`` holds the inner
        validation rows for an inner fold).
    """
    if cache_root is None:
        return preprocess_fold(
            inputs.X_log2,
            inputs.batch,
            spec.train_rids,
            spec.eval_rids,
            remove_pc1=remove_pc1,
        )
    return preprocess_fold_cached(
        inputs,
        spec.train_rids,
        spec.eval_rids,
        cache_dir=fold_cache_dir(cache_root, spec.rep, spec.outer, spec.inner),
        remove_pc1=remove_pc1,
    )
