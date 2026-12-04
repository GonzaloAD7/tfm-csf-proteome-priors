"""Generic nested-CV runner and prediction store.

Every arm of the project runs through :func:`run_nested_cv`, so that all of
them share one protocol (ADR-0024):

1. for each repetition and outer fold, the arm is **tuned on the inner folds**
   of that outer train fold (:meth:`Arm.tune`);
2. it is **refitted on the whole outer train fold** with the chosen
   hyperparameters (:meth:`Arm.fit`), once per mask and per seed;
3. it **predicts the outer test fold** (:meth:`Arm.predict_risk`), and the
   runner scores the fold and writes the prediction store.

Nothing is shared between repetitions or outer folds: every (repetition, outer
fold) is an independent unit of work, tuning included (ADR-0024 item 2), and
the units are what runs in parallel.

Anti-leakage contract (no statistic of a test fold reaches a fit), enforced
here rather than left to each arm:

* the proteome of a fold comes from
  :func:`tfm.data.fold_pipeline.fold_matrices`, fitted on that fold's train
  RIDs; inner folds refit the whole chain on inner-train;
* :meth:`Arm.tune` receives the outer train fold and its inner folds only;
* :meth:`Arm.predict_risk` receives the test fold **without outcomes**
  (:meth:`FoldData.without_outcomes`), so a prediction cannot depend on a test
  label;
* the runner checks that no arm modified the shared fold data in place.

The prediction store (the statistics of the contrasts read only these files):

* ``<predictions_dir>/<arm>.parquet``: one row per (``rep``, ``outer_fold``,
  ``RID``, ``mask_id``, ``seed``) with ``risk`` and optional ``surv_<days>``
  columns. ``mask_id`` is ``none`` for arms without masks; ``seed`` is ``-1``
  for a deterministic model and for the mean over seeds (within one mask).
* ``<predictions_dir>/inner/<arm>.parquet``: the same for the inner validation
  folds (plus ``inner_fold``), predicted by models fitted on inner-train with
  the chosen hyperparameters. Nested stacking needs them.
* ``<predictions_dir>/artifacts/<arm>__<key>.parquet``: per-fit tables an arm
  returns through the optional ``artifacts`` hook (coefficients,
  preselections).
* ``<fold_tables_dir>/<arm>.csv``: one row per (``rep``, ``outer_fold``,
  ``mask_id``) with Harrell's C and its pair counts, Uno's C, the
  time-dependent AUCs and the chosen hyperparameters (JSON). Aggregates only.
* ``<predictions_dir>/<arm>.meta.json``: what produced the store (arm
  configuration, data fingerprint, options, file hashes).

Gate G0 (ADR-0017, ADR-0028): :func:`run_nested_cv` refuses an arm with
``uses_proteomics=True`` on the real cohort unless the versioned
``configs/base.yaml`` has ``preregistration.g0_passed: true``
(:func:`g0_gate`). Synthetic data are never blocked.

Logs, error messages and the fold table hold counts and aggregates, never RIDs
(ADNI data use agreement).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import shutil
import time
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, cast, runtime_checkable

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from sksurv.exceptions import NoComparablePairException

from tfm.data.fold_pipeline import (
    FoldInputs,
    FoldSpec,
    file_sha256,
    fold_cache_root,
    fold_matrices,
    load_fold_inputs,
)
from tfm.data.outcomes import CENSOR_COLUMNS, select_slopes
from tfm.evaluation.metrics import (
    concordance_by_fold,
    concordance_counts,
    make_structured_target,
    time_dependent_auc,
    uno_c,
)
from tfm.utils.io import ensure_dir, project_root
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: Bump when the runner changes what it computes: stores and checkpoints
#: written by another version are then refused instead of merged.
RUNNER_VERSION: int = 1
#: ``mask_id`` of arms that use no mask.
NO_MASK: str = "none"
#: ``seed`` of a deterministic model and of the mean over seeds.
SEED_AVERAGE: int = -1
#: Prefix of the survival columns, ``surv_<days>``.
SURV_PREFIX: str = "surv_"
#: Tolerance of the store check: C_w from the fold table against the predictions.
CW_TOL: float = 1e-12

LABEL_COLUMNS: tuple[str, ...] = ("event", "time", "censor_time", "slope")
PREDICTION_KEYS: tuple[str, ...] = ("rep", "outer_fold", "RID", "mask_id", "seed")
INNER_KEYS: tuple[str, ...] = (
    "rep",
    "outer_fold",
    "inner_fold",
    "RID",
    "mask_id",
    "seed",
)
FOLD_KEYS: tuple[str, ...] = ("rep", "outer_fold", "mask_id")
ARTIFACT_KEYS: tuple[str, ...] = ("rep", "outer_fold", "mask_id", "seed")
#: Separates a store's name from an artifact key in the artifact file names
#: (``<store>__<key>.parquet``) and an arm from its variant in a store name
#: (``<arm>__<variant>``); never part of an artifact key.
ARTIFACT_SEPARATOR: str = "__"
FOLD_TABLE_COLUMNS: tuple[str, ...] = (
    "rep",
    "outer_fold",
    "mask_id",
    "n_train",
    "n_test",
    "n_events",
    "c_harrell",
    "n_concordant",
    "n_comparable",
    "uno_c",
    "auc_24",
    "auc_36",
    "params",
)
#: Time-dependent AUC columns of the fold table (their horizons come from the
#: config, ``nested_cv.auc_days``).
AUC_COLUMNS: tuple[str, ...] = ("auc_24", "auc_36")

Role = Literal["train", "eval"]
Mode = Literal["merge", "replace"]
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


# -----------------------------------------------------------------------------
# Gate G0.
# -----------------------------------------------------------------------------


class G0NotPassedError(RuntimeError):
    """A proteomic arm was asked to run on the real cohort before Gate G0."""


@dataclass(frozen=True)
class G0Gate:
    """State of the preregistration gate.

    Attributes:
        open: ``True`` only when ``preregistration.g0_passed`` is the boolean
            ``true``.
        reason: Why the gate is open or closed (for the error message).
    """

    open: bool
    reason: str


def _gate_from_block(block: Any, source: str) -> G0Gate:
    """Read a ``preregistration`` mapping; anything unexpected closes the gate."""
    if not isinstance(block, Mapping):
        return G0Gate(False, f"{source} has no `preregistration` block")
    if block.get("g0_passed") is not True:
        return G0Gate(False, f"{source}: preregistration.g0_passed is not true")
    return G0Gate(True, f"{source}: G0 passed")


def read_g0_gate(base_yaml: Path) -> G0Gate:
    """Read the gate from a versioned ``base.yaml`` (no Hydra composition).

    Args:
        base_yaml: Path of ``configs/base.yaml``.

    Returns:
        The gate; closed if the file or the key is missing.
    """
    path = Path(base_yaml)
    if not path.exists():
        return G0Gate(False, f"{path.name} not found")
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    block = raw.get("preregistration") if isinstance(raw, dict) else None
    return _gate_from_block(block, path.name)


def g0_gate(cfg: DictConfig | None = None, *, base_yaml: Path | None = None) -> G0Gate:
    """The gate a run must respect (ADR-0017, ADR-0028).

    The versioned ``configs/base.yaml`` is the authority: a command-line
    override (``preregistration.g0_passed=true``) cannot open the gate, because
    only the author opens it, by editing that file after registering the
    preregistration. A composed config can still close it.

    Args:
        cfg: The composed config of the run, or ``None`` to read the file only.
        base_yaml: The versioned file; default ``<repo>/configs/base.yaml``.

    Returns:
        The gate, open only if the file opens it and ``cfg`` agrees.
    """
    path = base_yaml if base_yaml is not None else project_root() / "configs/base.yaml"
    file_gate = read_g0_gate(Path(path))
    if cfg is None:
        return file_gate
    node = cfg.get("preregistration")
    block = None if node is None else OmegaConf.to_container(node, resolve=True)
    composed = _gate_from_block(block, "the composed config")
    if file_gate.open and composed.open:
        return file_gate
    if composed.open and not file_gate.open:
        return G0Gate(
            False,
            f"the composed config opens G0 but {Path(path).name} does not "
            f"({file_gate.reason}); an override cannot open the gate",
        )
    if file_gate.open:
        return G0Gate(False, f"{composed.reason} (it disagrees with the file)")
    return file_gate


# -----------------------------------------------------------------------------
# Cohort data.
# -----------------------------------------------------------------------------


def _rid_index(values: Any) -> pd.Index:
    index = pd.Index(np.asarray(values, dtype=np.int64), name="RID")
    if not index.is_unique:
        raise ValueError(f"{int(index.duplicated().sum())} RIDs are repeated.")
    return index


def _data_fingerprint(
    labels: pd.DataFrame, clinical: pd.DataFrame, proteome: FoldInputs | None
) -> str:
    """sha256 of everything a model can read from the cohort."""
    digest = hashlib.sha256()
    digest.update(np.asarray(labels.index, dtype=np.int64).tobytes())
    digest.update(labels["event"].to_numpy(dtype=np.uint8).tobytes())
    for column in ("time", "censor_time", "slope"):
        digest.update(labels[column].to_numpy(dtype=np.float64).tobytes())
    digest.update("|".join(str(c) for c in clinical.columns).encode("utf-8"))
    hashed = pd.util.hash_pandas_object(clinical, index=True)
    digest.update(hashed.to_numpy(dtype=np.uint64).tobytes())
    digest.update(
        ("none" if proteome is None else proteome.input_sha256).encode("ascii")
    )
    return digest.hexdigest()


@dataclass(frozen=True)
class CohortData:
    """Everything the runner hands to the arms, for the whole cohort.

    Build it with :func:`load_cohort_data` (real cohort) or
    :func:`make_cohort_data` (synthetic data).

    Attributes:
        labels: Index ``RID``; columns ``event`` (bool), ``time`` (days to the
            event or to censoring, T_i), ``censor_time`` (C_i: the converters'
            end of follow-up under the configured rule, T_i for the censored;
            NaN when not loaded) and ``slope`` (decline slope per year; NaN
            when the patient has none).
        clinical: Baseline covariates, same RIDs and order as ``labels``.
        proteome: Inputs of the fold pipeline, or ``None``.
        real: ``True`` for the ADNI cohort; the G0 guard applies to it.
        gate: The G0 gate read when the data were loaded (real cohort only).
        fingerprint: sha256 of the contents (computed when left empty).
    """

    labels: pd.DataFrame
    clinical: pd.DataFrame
    proteome: FoldInputs | None = None
    real: bool = False
    gate: G0Gate | None = None
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if tuple(self.labels.columns) != LABEL_COLUMNS:
            raise ValueError(f"labels must have exactly the columns {LABEL_COLUMNS}.")
        if not self.labels.index.is_unique:
            raise ValueError("labels has repeated RIDs.")
        if not self.labels.index.equals(self.clinical.index):
            raise ValueError("labels and clinical must share the same RID index.")
        time_ = self.labels["time"].to_numpy(dtype=np.float64)
        if not np.isfinite(time_).all() or bool((time_ < 0).any()):
            raise ValueError("labels.time must be finite and non-negative.")
        if self.proteome is not None:
            n_missing = len(set(self.labels.index) - set(self.proteome.X_log2.index))
            if n_missing:
                raise ValueError(f"{n_missing} RIDs have no proteome.")
        if not self.fingerprint:
            object.__setattr__(
                self,
                "fingerprint",
                _data_fingerprint(self.labels, self.clinical, self.proteome),
            )

    @property
    def n(self) -> int:
        """Number of patients."""
        return int(self.labels.shape[0])


def make_cohort_data(
    rids: npt.ArrayLike,
    time: npt.ArrayLike,
    event: npt.ArrayLike,
    clinical: pd.DataFrame,
    *,
    censor_time: npt.ArrayLike | None = None,
    slope: npt.ArrayLike | None = None,
    proteome: FoldInputs | None = None,
) -> CohortData:
    """Build a :class:`CohortData` from arrays (synthetic data, tests).

    Args:
        rids: Patient identifiers, unique.
        time: Days to the event or to censoring, aligned to ``rids``.
        event: Event indicators, aligned to ``rids``.
        clinical: Covariates; either indexed by ``RID`` (reordered to
            ``rids``) or with as many rows as ``rids``, in their order.
        censor_time: C_i aligned to ``rids``; NaN when omitted.
        slope: Decline slopes aligned to ``rids``; NaN when omitted.
        proteome: Fold-pipeline inputs, for arms that use the proteome.

    Returns:
        A cohort with ``real=False`` (never blocked by the G0 guard).
    """
    index = _rid_index(rids)
    n = len(index)
    nan = np.full(n, np.nan, dtype=np.float64)
    labels = pd.DataFrame(
        {
            "event": np.asarray(event).astype(bool),
            "time": np.asarray(time, dtype=np.float64),
            "censor_time": (
                nan if censor_time is None else np.asarray(censor_time, np.float64)
            ),
            "slope": nan if slope is None else np.asarray(slope, np.float64),
        },
        index=index,
    )
    if clinical.index.name == "RID" or "RID" not in clinical.columns:
        frame = clinical
    else:
        frame = clinical.set_index("RID")
    if set(frame.index) == set(index) and frame.index.is_unique:
        frame = frame.loc[index]
    elif len(frame) == n:
        frame = frame.set_axis(index, axis=0)
    else:
        raise ValueError("clinical does not match the RIDs.")
    frame.index = index
    return CohortData(labels=labels, clinical=frame, proteome=proteome)


def _rid_indexed(frame: pd.DataFrame, what: str) -> pd.DataFrame:
    out = frame.set_index("RID") if "RID" in frame.columns else frame.copy()
    out.index = _rid_index(out.index)
    if out.empty:
        raise ValueError(f"{what} is empty.")
    return out


def load_cohort_data(
    cfg: DictConfig,
    *,
    with_proteomics: bool,
    censoring_rule: str | None = None,
    base_yaml: Path | None = None,
) -> CohortData:
    """Load the real cohort for the runner (labels, covariates, proteome).

    The gate is checked **before** the proteome is read: with
    ``with_proteomics=True`` and G0 closed nothing is loaded.

    Args:
        cfg: A composed config stacking ``base`` and ``data: adni``.
        with_proteomics: Also load the fold-pipeline inputs (needs G0).
        censoring_rule: Converters' censoring rule, a key of
            :data:`tfm.data.outcomes.CENSOR_COLUMNS`; default
            ``cfg.nested_cv.converter_censoring``.
        base_yaml: Versioned base config holding the gate (tests only).

    Returns:
        The cohort with ``real=True`` and its gate.

    Raises:
        G0NotPassedError: ``with_proteomics`` while G0 is closed.
        ValueError: If the input tables disagree (counts only in the message).
    """
    gate = g0_gate(cfg, base_yaml=base_yaml)
    if with_proteomics and not gate.open:
        raise G0NotPassedError(
            "The proteome cannot be loaded next to the outcomes before Gate G0 "
            f"(ADR-0017, ADR-0028): {gate.reason}."
        )
    rule = str(
        cfg.nested_cv.converter_censoring if censoring_rule is None else censoring_rule
    )
    if rule not in CENSOR_COLUMNS:
        raise ValueError(
            f"Unknown censoring rule {rule!r}; expected one of "
            f"{sorted(CENSOR_COLUMNS)}."
        )
    outputs = cfg.data.outputs
    cohort = _rid_indexed(
        pd.read_parquet(Path(str(outputs.cohort_parquet))), "cohort.parquet"
    )
    covariates = _rid_indexed(
        pd.read_parquet(Path(str(outputs.covariates_parquet))), "covariates"
    )
    followup = _rid_indexed(
        pd.read_parquet(Path(str(outputs.converter_followup_parquet))),
        "converter_followup.parquet",
    )
    slopes = select_slopes(pd.read_parquet(Path(str(outputs.decline_slopes_parquet))))

    index = cohort.index
    for what, other in (("covariates", covariates), ("follow-up", followup)):
        n_diff = len(set(index) ^ set(other.index))
        if n_diff:
            raise ValueError(f"cohort and {what} differ in {n_diff} RIDs.")
    event = cohort["event"].astype(bool)
    time_ = cohort["time_to_event_days"].astype(float)
    censor = followup.loc[index, CENSOR_COLUMNS[rule]].astype(float)
    n_before = int((censor.to_numpy() < time_.to_numpy()).sum())
    n_censored_moved = int((censor.to_numpy() != time_.to_numpy())[~event].sum())
    if n_before or n_censored_moved:
        raise ValueError(
            f"converter follow-up is inconsistent: {n_before} patients with "
            f"C_i < T_i, {n_censored_moved} censored patients with C_i != T_i."
        )
    n_extra_slopes = len(set(slopes.index) - set(index))
    if n_extra_slopes:
        raise ValueError(f"{n_extra_slopes} decline slopes are outside the cohort.")
    labels = pd.DataFrame(
        {
            "event": event.to_numpy(),
            "time": time_.to_numpy(),
            "censor_time": censor.to_numpy(),
            "slope": slopes.reindex(index).to_numpy(dtype=np.float64),
        },
        index=index,
    )
    proteome = load_fold_inputs(cfg) if with_proteomics else None
    data = CohortData(
        labels=labels,
        clinical=covariates.loc[index],
        proteome=proteome,
        real=True,
        gate=gate,
    )
    logger.info(
        "Cohort loaded: %d patients, %d events, %d with a decline slope, "
        "censoring rule %r, proteome %s.",
        data.n,
        int(labels["event"].sum()),
        int(labels["slope"].notna().sum()),
        rule,
        "loaded" if proteome is not None else "not loaded",
    )
    return data


# -----------------------------------------------------------------------------
# Fold data and the arm protocol.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldData:
    """What an arm sees of one set of patients in one fold.

    Arms must treat every array and frame as read-only: the same object is
    shared by all the masks and seeds of the fold (the runner checks it).

    Attributes:
        rep: Repetition (1-based).
        outer: Outer fold (0-based).
        inner: Inner fold (0-based), or ``None`` on the outer level.
        role: ``"train"``, or ``"eval"`` for the outer test fold and the inner
            validation folds.
        rids: Patients, in the order of every array and frame.
        clinical: Baseline covariates (index ``RID``).
        X: Preprocessed proteome (float32, index ``RID``, fitted on the train
            RIDs of this fold), or ``None`` when the arm does not use it.
        time: Days to the event or censoring, T_i; ``None`` once blinded.
        event: Event indicators; ``None`` once blinded.
        censor_time: Censoring times C_i (NaN if not loaded); ``None`` once
            blinded.
        slope: Decline slopes (NaN where missing); ``None`` once blinded.
    """

    rep: int
    outer: int
    inner: int | None
    role: Role
    rids: tuple[int, ...]
    clinical: pd.DataFrame
    X: pd.DataFrame | None = None
    time: FloatArray | None = None
    event: BoolArray | None = None
    censor_time: FloatArray | None = None
    slope: FloatArray | None = None

    @property
    def n(self) -> int:
        """Number of patients."""
        return len(self.rids)

    @property
    def fold_key(self) -> tuple[int, int, int | None]:
        """``(rep, outer, inner)``: the identity of the fold, never of a seed."""
        return (self.rep, self.outer, self.inner)

    @property
    def has_outcomes(self) -> bool:
        """``False`` for the blinded copy handed to ``predict_*``."""
        return self.time is not None and self.event is not None

    @property
    def y(self) -> np.ndarray:
        """The scikit-survival structured target of these patients."""
        if self.time is None or self.event is None:
            raise RuntimeError(
                "This FoldData carries no outcomes: predictions cannot read labels."
            )
        return make_structured_target(self.event, self.time)

    def without_outcomes(self) -> FoldData:
        """A copy with every outcome removed (what ``predict_*`` receives)."""
        return replace(self, time=None, event=None, censor_time=None, slope=None)


class InnerFold(NamedTuple):
    """One inner split of an outer train fold.

    Attributes:
        train: Inner train fold; its proteome is preprocessed on itself.
        val: Inner validation fold, with outcomes (tuning scores it).
    """

    train: FoldData
    val: FoldData


@runtime_checkable
class Arm(Protocol):
    """A model family that runs through :func:`run_nested_cv`.

    Required members are below. Optional members, used when present:

    * ``predict_survival(model, test, times) -> ndarray`` of shape
      ``(test.n, len(times))`` with Ŝ(t | x) in ``[0, 1]``: stored as
      ``surv_<days>`` columns.
    * ``for_mask(mask_id) -> Arm``: the arm bound to one mask. Without it the
      only accepted ``mask_id`` is ``"none"``.
    * ``tuning_group(mask_id) -> str``: masks with the same group share one
      call to :meth:`tune` per outer fold (made on the arm bound to the
      group's first mask). Default: every mask is tuned on its own. An arm
      that tunes a family on fixed masks (the permuted arm, tuned on the mean
      over fixed masks for equal treatment of the arms) names them in its own
      configuration, so the result does not depend on the masks of the call.
    * ``artifacts(model, train) -> Mapping[str, DataFrame]``: per-fit tables
      (coefficients, preselected proteins) stored with the fold identity.
      Aggregates of the fit only, never patient-level values.
    * ``config``: a JSON-serializable mapping with the arm's settings (grids,
      budgets). It identifies the arm in the store metadata; a store is never
      merged across different configurations.
    """

    name: str
    uses_proteomics: bool

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Choose hyperparameters from the inner folds of one outer train fold.

        Args:
            train: The outer train fold (for quantities such as a penalty
                path that are computed on it and reused in the inner folds).
            inner_folds: Its inner splits, each preprocessed on inner-train.
            rng: Generator derived from the global seed and the fold, the same
                for every mask of the fold.

        Returns:
            JSON-serializable hyperparameters; :meth:`fit` receives them after
            a JSON round trip (plain ``dict``/``list``/``float``/``str``).
        """
        ...

    def fit(self, train: FoldData, params: Mapping[str, Any], seed: int) -> Any:
        """Fit on ``train`` with ``params``.

        Args:
            train: Outer train fold, or an inner train fold for the stored
                inner predictions.
            params: Output of :meth:`tune` for this outer fold.
            seed: Model seed (initialization, batch order); ``-1`` when the
                runner was given no seeds, i.e. a deterministic arm.

        Returns:
            The fitted model, opaque to the runner.
        """
        ...

    def predict_risk(self, model: Any, test: FoldData) -> npt.NDArray[np.float64]:
        """Risk scores (higher = higher hazard) for ``test``, one per patient.

        ``test`` carries no outcomes.
        """
        ...


HorizonFn = Callable[[FoldData], Sequence[float]]


# -----------------------------------------------------------------------------
# Options, store layout and settings from the config.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalSettings:
    """Horizons of the secondary metrics of the fold table.

    Attributes:
        uno_tau_days: Truncation time τ of Uno's C, in days.
        auc_days: Horizon in days of each column of :data:`AUC_COLUMNS`.
    """

    uno_tau_days: float
    auc_days: Mapping[str, float]

    def __post_init__(self) -> None:
        if set(self.auc_days) != set(AUC_COLUMNS):
            raise ValueError(f"auc_days must have exactly the keys {AUC_COLUMNS}.")


@dataclass(frozen=True)
class RunnerOptions:
    """How :func:`run_nested_cv` computes; part of the store's identity.

    Attributes:
        eval: Horizons of the fold-table metrics.
        base_seed: Global seed (``cfg.seed``): tuning generator and the global
            RNG state at the start of every tune and fit derive from it and
            from the fold, never from the mask or the execution order.
        survival_times: Horizons in days at which ``predict_survival`` is
            stored (``surv_<days>``), the same in every fold.
        survival_times_fn: Optional module-level function of the **train**
            fold returning extra fold-specific horizons (for example the
            interval boundaries, which are quantiles of the train event
            times).
        store_inner: ``True`` stores inner-fold predictions for every mask,
            a tuple of mask ids only for those, ``False`` for none.
        remove_pc1: Preprocess with the train PC1 removed (Δ_bio⊥).
        fold_cache_root: Root of the fold-matrix cache, or ``None``.
        threads_per_worker: Torch and BLAS threads of each worker process
            (parallel runs only).
    """

    eval: EvalSettings
    base_seed: int
    survival_times: tuple[float, ...] = ()
    survival_times_fn: HorizonFn | None = None
    store_inner: bool | tuple[str, ...] = True
    remove_pc1: bool = False
    fold_cache_root: Path | None = None
    threads_per_worker: int = 1

    def identity(self) -> dict[str, Any]:
        """The fields that change results (not caches, threads or storage)."""
        fn = self.survival_times_fn
        return {
            "uno_tau_days": float(self.eval.uno_tau_days),
            "auc_days": {k: float(self.eval.auc_days[k]) for k in AUC_COLUMNS},
            "base_seed": int(self.base_seed),
            "survival_times": [float(t) for t in self.survival_times],
            "survival_times_fn": (
                None if fn is None else f"{fn.__module__}.{fn.__qualname__}"
            ),
            "remove_pc1": bool(self.remove_pc1),
        }


@dataclass(frozen=True)
class PredictionStore:
    """Where the runner writes.

    Attributes:
        predictions_dir: ``data/processed/predictions`` (patient-level, never
            versioned).
        fold_tables_dir: ``reports/tables/folds`` (aggregates).
        checkpoint_root: Where unfinished runs keep their finished masks, or
            ``None`` to disable checkpoints.
    """

    predictions_dir: Path
    fold_tables_dir: Path
    checkpoint_root: Path | None = None

    def predictions_path(self, name: str) -> Path:
        """Outer test predictions of a store."""
        return Path(self.predictions_dir) / f"{name}.parquet"

    def inner_path(self, name: str) -> Path:
        """Inner validation predictions of a store."""
        return Path(self.predictions_dir) / "inner" / f"{name}.parquet"

    def artifact_path(self, name: str, key: str) -> Path:
        """One artifact table of a store."""
        file_name = f"{name}{ARTIFACT_SEPARATOR}{key}.parquet"
        return Path(self.predictions_dir) / "artifacts" / file_name

    def meta_path(self, name: str) -> Path:
        """Metadata of a store."""
        return Path(self.predictions_dir) / f"{name}.meta.json"

    def fold_table_path(self, name: str) -> Path:
        """Per-fold table of a store."""
        return Path(self.fold_tables_dir) / f"{name}.csv"

    def checkpoint_dir(self, name: str) -> Path | None:
        """Checkpoint directory of a store, or ``None``."""
        if self.checkpoint_root is None:
            return None
        return Path(self.checkpoint_root) / name


def store_from_config(cfg: DictConfig) -> PredictionStore:
    """The project's store (``data.outputs`` of ``configs/data/adni.yaml``)."""
    outputs = cfg.data.outputs
    return PredictionStore(
        predictions_dir=Path(str(outputs.predictions_dir)),
        fold_tables_dir=Path(str(outputs.fold_tables_dir)),
        checkpoint_root=Path(str(outputs.nested_cv_checkpoint_dir)),
    )


def runner_options_from_config(
    cfg: DictConfig,
    *,
    remove_pc1: bool = False,
    survival_times_fn: HorizonFn | None = None,
) -> RunnerOptions:
    """Runner options from ``cfg.nested_cv`` and ``cfg.seed``.

    Args:
        cfg: A composed config stacking ``base`` and ``data: adni``.
        remove_pc1: Run on the PC1-removed proteome (Δ_bio⊥).
        survival_times_fn: Fold-specific horizons (see :class:`RunnerOptions`).

    Returns:
        The options every script of the main analysis uses.
    """
    block = cfg.nested_cv
    store_inner = block.store_inner_predictions
    if not isinstance(store_inner, bool):
        store_inner = tuple(str(m) for m in store_inner)
    return RunnerOptions(
        eval=EvalSettings(
            uno_tau_days=float(block.uno_tau_days),
            auc_days={k: float(block.auc_days[k]) for k in AUC_COLUMNS},
        ),
        base_seed=int(cfg.seed),
        survival_times=tuple(float(t) for t in block.survival_times_days),
        survival_times_fn=survival_times_fn,
        store_inner=store_inner,
        remove_pc1=remove_pc1,
        fold_cache_root=fold_cache_root(cfg) if bool(block.use_fold_cache) else None,
        threads_per_worker=int(block.threads_per_worker),
    )


def surv_column(days: float) -> str:
    """Column name of the survival probability at ``days``: ``surv_<days>``."""
    value = float(days)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"A survival horizon must be positive and finite: {days}.")
    return f"{SURV_PREFIX}{int(value) if value.is_integer() else repr(value)}"


def surv_days(column: str) -> float:
    """Horizon in days of a ``surv_<days>`` column."""
    if not column.startswith(SURV_PREFIX):
        raise ValueError(f"{column!r} is not a survival column.")
    return float(column[len(SURV_PREFIX) :])


# -----------------------------------------------------------------------------
# Small helpers.
# -----------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON-serializable.")


def _to_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=_json_default)


def _normalize_params(params: Any, where: str) -> dict[str, Any]:
    """JSON round trip of the tuned hyperparameters (a plain dict)."""
    if not isinstance(params, Mapping):
        raise TypeError(f"{where}: tune must return a mapping, got {type(params)}.")
    out = json.loads(_to_json(dict(params)))
    return cast(dict[str, Any], out)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rids_sha256(rids: Iterable[int]) -> str:
    return _sha256_text(",".join(str(int(r)) for r in rids))


def _derived_seed(*parts: int) -> int:
    """A reproducible 31-bit seed from non-negative integer parts."""
    sequence = np.random.SeedSequence([int(p) for p in parts])
    return int(sequence.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def _check_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"{what} {name!r} must be made of letters, digits, '_', '.' or '-'."
        )
    return name


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, path)


# -----------------------------------------------------------------------------
# Scoring of one fold.
# -----------------------------------------------------------------------------


def score_fold(
    y_train: np.ndarray,
    y_test: np.ndarray,
    risk: npt.ArrayLike,
    settings: EvalSettings,
) -> dict[str, float | int]:
    """Metrics of one outer test fold (the fold-table columns).

    Harrell's C with its pair counts, Uno's C truncated at τ and the
    time-dependent AUCs; every IPCW weight comes from ``y_train``. A metric
    that cannot be estimated on the fold (no comparable pair, a horizon
    outside the follow-up, τ beyond the train follow-up) is NaN.

    Args:
        y_train: Structured target of the outer train fold.
        y_test: Structured target of the outer test fold.
        risk: Risk scores of the test patients.
        settings: Horizons.

    Returns:
        ``n_test``, ``n_events``, ``c_harrell``, ``n_concordant``,
        ``n_comparable``, ``uno_c``, ``auc_24`` and ``auc_36``.
    """
    scores = np.asarray(risk, dtype=np.float64)
    n_concordant, n_comparable = concordance_counts(
        y_test["time"], y_test["event"], scores
    )
    try:
        uno = uno_c(y_train, y_test, scores, settings.uno_tau_days)
    except (ValueError, NoComparablePairException):
        uno = float("nan")
    horizons = [float(settings.auc_days[c]) for c in AUC_COLUMNS]
    aucs = time_dependent_auc(y_train, y_test, scores, horizons)
    out: dict[str, float | int] = {
        "n_test": int(len(y_test)),
        "n_events": int(np.asarray(y_test["event"]).sum()),
        "c_harrell": n_concordant / n_comparable if n_comparable else float("nan"),
        "n_concordant": float(n_concordant),
        "n_comparable": int(n_comparable),
        "uno_c": float(uno),
    }
    for column, value in zip(AUC_COLUMNS, aucs, strict=True):
        out[column] = float(value)
    return out


# -----------------------------------------------------------------------------
# One unit of work: (repetition, outer fold).
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _UnitPlan:
    """Everything a worker needs for one (repetition, outer fold)."""

    rep: int
    outer: int
    train_rids: tuple[int, ...]
    test_rids: tuple[int, ...]
    inner_rids: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    mask_ids: tuple[str, ...]
    inner_mask_ids: frozenset[str]
    seeds: tuple[int, ...]
    run_key: str
    checkpoint_dir: Path | None
    resume: bool

    @property
    def unit_key(self) -> str:
        """Identity of the unit: run configuration plus its RID lists."""
        inner = ";".join(
            f"{_rids_sha256(tr)}:{_rids_sha256(va)}" for tr, va in self.inner_rids
        )
        return _sha256_text(
            f"{self.run_key}|{self.rep}|{self.outer}|"
            f"{_rids_sha256(self.train_rids)}|{_rids_sha256(self.test_rids)}|{inner}"
        )


@dataclass
class MaskResult:
    """Outputs of one mask in one unit (also the checkpoint payload).

    Attributes:
        mask_id: The mask.
        predictions: Outer test rows: ``RID``, ``seed``, ``risk``, ``surv_*``.
        inner: Inner validation rows: ``inner_fold``, ``RID``, ``seed``,
            ``risk``.
        fold_row: The fold-table row, without ``rep`` and ``outer_fold``.
        artifacts: Artifact tables by key, each with a ``seed`` column.
        seconds: Wall time of the fits and predictions of this mask.
    """

    mask_id: str
    predictions: pd.DataFrame
    inner: pd.DataFrame
    fold_row: dict[str, Any]
    artifacts: dict[str, pd.DataFrame] = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class _UnitResult:
    rep: int
    outer: int
    masks: list[MaskResult]
    n_resumed: int
    n_tuned: int
    seconds: float
    seconds_preprocess: float


def _fold_data(
    data: CohortData,
    plan: _UnitPlan,
    inner: int | None,
    role: Role,
    rids: tuple[int, ...],
    X: pd.DataFrame | None,
) -> FoldData:
    rows = list(rids)
    labels = data.labels.loc[rows]
    if X is not None and tuple(int(r) for r in X.index) != rids:
        raise RuntimeError("The preprocessed proteome does not follow the fold order.")
    return FoldData(
        rep=plan.rep,
        outer=plan.outer,
        inner=inner,
        role=role,
        rids=rids,
        clinical=data.clinical.loc[rows],
        X=X,
        time=labels["time"].to_numpy(dtype=np.float64),
        event=labels["event"].to_numpy(dtype=np.bool_),
        censor_time=labels["censor_time"].to_numpy(dtype=np.float64),
        slope=labels["slope"].to_numpy(dtype=np.float64),
    )


def _checksum(fold: FoldData) -> int:
    """A cheap fingerprint of a FoldData, to detect in-place modification."""
    crc = 0
    for array in (fold.time, fold.event, fold.censor_time, fold.slope):
        if array is not None:
            crc = zlib.crc32(np.ascontiguousarray(array).tobytes(), crc)
    if fold.X is not None:
        crc = zlib.crc32(np.ascontiguousarray(fold.X.to_numpy()).tobytes(), crc)
    hashed = pd.util.hash_pandas_object(fold.clinical, index=True)
    return zlib.crc32(hashed.to_numpy(dtype=np.uint64).tobytes(), crc)


class _UnitData:
    """Lazily built fold data of one unit (nothing is built on a full resume)."""

    def __init__(
        self,
        data: CohortData,
        plan: _UnitPlan,
        options: RunnerOptions,
        uses_proteomics: bool,
    ) -> None:
        self._data = data
        self._plan = plan
        self._options = options
        self._uses_proteomics = uses_proteomics
        self._outer: tuple[FoldData, FoldData] | None = None
        self._inner: tuple[InnerFold, ...] | None = None
        self._checksums: list[tuple[FoldData, int]] = []
        self.seconds_preprocess = 0.0

    def _pair(
        self, inner: int | None, train_rids: tuple[int, ...], eval_rids: tuple[int, ...]
    ) -> tuple[FoldData, FoldData]:
        X_train: pd.DataFrame | None = None
        X_eval: pd.DataFrame | None = None
        if self._uses_proteomics:
            if self._data.proteome is None:
                raise RuntimeError("The cohort data carry no proteome.")
            t0 = time.perf_counter()
            matrices = fold_matrices(
                self._data.proteome,
                FoldSpec(
                    self._plan.rep, self._plan.outer, inner, train_rids, eval_rids
                ),
                remove_pc1=self._options.remove_pc1,
                cache_root=self._options.fold_cache_root,
            )
            self.seconds_preprocess += time.perf_counter() - t0
            X_train, X_eval = matrices.X_train, matrices.X_test
        train = _fold_data(self._data, self._plan, inner, "train", train_rids, X_train)
        evaluation = _fold_data(
            self._data, self._plan, inner, "eval", eval_rids, X_eval
        )
        self._checksums += [
            (train, _checksum(train)),
            (evaluation, _checksum(evaluation)),
        ]
        return train, evaluation

    def outer(self) -> tuple[FoldData, FoldData]:
        """``(train, test)`` of the outer fold; the test carries outcomes."""
        if self._outer is None:
            self._outer = self._pair(None, self._plan.train_rids, self._plan.test_rids)
        return self._outer

    def inner(self) -> tuple[InnerFold, ...]:
        """The inner folds, each preprocessed on its own inner train."""
        if self._inner is None:
            self._inner = tuple(
                InnerFold(*self._pair(j, train_rids, val_rids))
                for j, (train_rids, val_rids) in enumerate(self._plan.inner_rids)
            )
        return self._inner

    def n_modified(self) -> int:
        """How many FoldData objects an arm changed in place (must be 0)."""
        return sum(_checksum(fold) != crc for fold, crc in self._checksums)


def _bind(arm: Arm, mask_id: str) -> Arm:
    for_mask = getattr(arm, "for_mask", None)
    if for_mask is None:
        if mask_id != NO_MASK:
            raise ValueError(
                f"Arm {arm.name!r} has no `for_mask`: its only mask_id is {NO_MASK!r}."
            )
        return arm
    bound = for_mask(mask_id)
    if not isinstance(bound, Arm):
        raise TypeError(f"{arm.name}.for_mask({mask_id!r}) did not return an Arm.")
    return bound


def _tuning_group(arm: Arm, mask_id: str) -> str:
    group_of = getattr(arm, "tuning_group", None)
    return mask_id if group_of is None else _check_name(str(group_of(mask_id)), "group")


def _as_risk(values: Any, n: int, where: str) -> FloatArray:
    risk = np.asarray(values, dtype=np.float64)
    if risk.shape != (n,):
        raise ValueError(
            f"{where}: predict_risk returned shape {risk.shape}, not ({n},)."
        )
    if not np.isfinite(risk).all():
        raise ValueError(
            f"{where}: {int((~np.isfinite(risk)).sum())} risk scores are not finite."
        )
    return risk


def _as_survival(values: Any, n: int, n_times: int, where: str) -> FloatArray:
    surv = np.asarray(values, dtype=np.float64)
    if surv.shape != (n, n_times):
        raise ValueError(
            f"{where}: predict_survival returned shape {surv.shape}, "
            f"not ({n}, {n_times})."
        )
    if not np.isfinite(surv).all() or bool((surv < 0).any()) or bool((surv > 1).any()):
        raise ValueError(f"{where}: survival probabilities must lie in [0, 1].")
    return surv


def _horizons(options: RunnerOptions, train: FoldData) -> tuple[float, ...]:
    times = [float(t) for t in options.survival_times]
    if options.survival_times_fn is not None:
        times += [float(t) for t in options.survival_times_fn(train)]
    unique = sorted(set(times))
    for t in unique:
        surv_column(t)
    return tuple(unique)


def _reseed(
    options: RunnerOptions, plan: _UnitPlan, inner: int | None, seed: int
) -> None:
    """Global RNG state = f(global seed, fold, model seed): never the mask."""
    level = 0 if inner is None else inner + 1
    set_all_seeds(
        _derived_seed(options.base_seed, plan.rep, plan.outer, level, seed + 1)
    )


def _checkpoint_path(directory: Path, kind: str, name: str, suffix: str) -> Path:
    return directory / f"{kind}__{name}.{suffix}"


def _load_tune(plan: _UnitPlan, group: str) -> dict[str, Any] | None:
    if plan.checkpoint_dir is None or not plan.resume:
        return None
    path = _checkpoint_path(plan.checkpoint_dir, "tune", group, "json")
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if payload.get("key") != _sha256_text(f"{plan.unit_key}|tune|{group}"):
        return None
    return cast(dict[str, Any], payload["params"])


def _save_tune(plan: _UnitPlan, group: str, params: dict[str, Any]) -> None:
    if plan.checkpoint_dir is None:
        return
    payload = {"key": _sha256_text(f"{plan.unit_key}|tune|{group}"), "params": params}
    _atomic_write_bytes(
        _checkpoint_path(plan.checkpoint_dir, "tune", group, "json"),
        _to_json(payload).encode("utf-8"),
    )


def _mask_key(plan: _UnitPlan, mask_id: str) -> str:
    return _sha256_text(
        f"{plan.unit_key}|mask|{mask_id}|{list(plan.seeds)}|"
        f"{mask_id in plan.inner_mask_ids}"
    )


def _load_mask(plan: _UnitPlan, mask_id: str) -> MaskResult | None:
    if plan.checkpoint_dir is None or not plan.resume:
        return None
    path = _checkpoint_path(plan.checkpoint_dir, "mask", mask_id, "pkl")
    if not path.exists():
        return None
    try:
        payload = pickle.loads(path.read_bytes())
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
        return None
    if not isinstance(payload, dict) or payload.get("key") != _mask_key(plan, mask_id):
        return None
    result = payload.get("result")
    return result if isinstance(result, MaskResult) else None


def _save_mask(plan: _UnitPlan, result: MaskResult) -> None:
    if plan.checkpoint_dir is None:
        return
    payload = {"key": _mask_key(plan, result.mask_id), "result": result}
    _atomic_write_bytes(
        _checkpoint_path(plan.checkpoint_dir, "mask", result.mask_id, "pkl"),
        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL),
    )


def _tune(
    bound: Arm, group: str, unit: _UnitData, plan: _UnitPlan, options: RunnerOptions
) -> tuple[dict[str, Any], bool]:
    """Hyperparameters of one tuning group; ``True`` if tune actually ran."""
    cached = _load_tune(plan, group)
    if cached is not None:
        return cached, False
    train, _ = unit.outer()
    inner = unit.inner()
    # One generator per fold, the same for every group: no mask family gets a
    # different search stream (equal treatment of the arms).
    rng = np.random.default_rng(
        np.random.SeedSequence([options.base_seed, plan.rep, plan.outer])
    )
    _reseed(options, plan, None, SEED_AVERAGE)
    where = f"{bound.name} rep {plan.rep} outer {plan.outer} group {group!r}"
    params = _normalize_params(bound.tune(train, inner, rng), where)
    _save_tune(plan, group, params)
    return params, True


def _fit_predict(
    bound: Arm,
    train: FoldData,
    evaluation: FoldData,
    params: Mapping[str, Any],
    seed: int,
    times: tuple[float, ...],
    where: str,
) -> tuple[Any, FloatArray, FloatArray | None]:
    model = bound.fit(train, params, seed)
    blind = evaluation.without_outcomes()
    risk = _as_risk(bound.predict_risk(model, blind), evaluation.n, where)
    surv: FloatArray | None = None
    predict_survival = getattr(bound, "predict_survival", None)
    if predict_survival is not None and times:
        surv = _as_survival(
            predict_survival(model, blind, list(times)), evaluation.n, len(times), where
        )
    return model, risk, surv


def _with_seed_average(
    by_seed: dict[int, FloatArray], seeds: tuple[int, ...]
) -> dict[int, FloatArray]:
    """Add the mean over seeds as ``seed = -1`` (within one mask)."""
    if not seeds:
        return by_seed
    out = dict(by_seed)
    out[SEED_AVERAGE] = np.mean([by_seed[s] for s in seeds], axis=0)
    return out


def _run_mask(
    bound: Arm,
    mask_id: str,
    params: dict[str, Any],
    unit: _UnitData,
    plan: _UnitPlan,
    options: RunnerOptions,
) -> MaskResult:
    t0 = time.perf_counter()
    train, test = unit.outer()
    times = _horizons(options, train)
    fit_seeds = plan.seeds or (SEED_AVERAGE,)
    where = f"{bound.name} rep {plan.rep} outer {plan.outer} mask {mask_id!r}"
    artifacts_of = getattr(bound, "artifacts", None)

    risks: dict[int, FloatArray] = {}
    survs: dict[int, FloatArray] = {}
    artifacts: dict[str, list[pd.DataFrame]] = {}
    for seed in fit_seeds:
        _reseed(options, plan, None, seed)
        model, risks[seed], surv = _fit_predict(
            bound, train, test, params, seed, times, where
        )
        if surv is not None:
            survs[seed] = surv
        if artifacts_of is not None:
            for key, table in artifacts_of(model, train).items():
                _check_name(str(key), "artifact key")
                if ARTIFACT_SEPARATOR in str(key):
                    raise ValueError(
                        f"{where}: artifact key {key!r} contains "
                        f"{ARTIFACT_SEPARATOR!r}, which separates a store's name "
                        "from its keys."
                    )
                tagged = table.reset_index(drop=True).copy()
                tagged.insert(0, "seed", seed)
                artifacts.setdefault(str(key), []).append(tagged)
    risks = _with_seed_average(risks, plan.seeds)
    if survs:
        survs = _with_seed_average(survs, plan.seeds)

    frames: list[pd.DataFrame] = []
    for seed in sorted(risks):
        frame = pd.DataFrame({"RID": test.rids, "seed": seed, "risk": risks[seed]})
        if seed in survs:
            for k, t in enumerate(times):
                frame[surv_column(t)] = survs[seed][:, k]
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)

    fold_row: dict[str, Any] = {
        "mask_id": mask_id,
        "n_train": train.n,
        **score_fold(train.y, test.y, risks[SEED_AVERAGE], options.eval),
        "params": _to_json(params),
    }

    inner_frames: list[pd.DataFrame] = []
    if mask_id in plan.inner_mask_ids:
        for j, inner in enumerate(unit.inner()):
            inner_risks: dict[int, FloatArray] = {}
            for seed in fit_seeds:
                _reseed(options, plan, j, seed)
                _, inner_risks[seed], _ = _fit_predict(
                    bound,
                    inner.train,
                    inner.val,
                    params,
                    seed,
                    (),
                    f"{where} inner {j}",
                )
            inner_risks = _with_seed_average(inner_risks, plan.seeds)
            for seed in sorted(inner_risks):
                inner_frames.append(
                    pd.DataFrame(
                        {
                            "inner_fold": j,
                            "RID": inner.val.rids,
                            "seed": seed,
                            "risk": inner_risks[seed],
                        }
                    )
                )
    inner_predictions = (
        pd.concat(inner_frames, ignore_index=True)
        if inner_frames
        else pd.DataFrame(columns=["inner_fold", "RID", "seed", "risk"])
    )
    return MaskResult(
        mask_id=mask_id,
        predictions=predictions,
        inner=inner_predictions,
        fold_row=fold_row,
        artifacts={k: pd.concat(v, ignore_index=True) for k, v in artifacts.items()},
        seconds=time.perf_counter() - t0,
    )


def _run_unit(
    arm: Arm,
    data: CohortData,
    plan: _UnitPlan,
    options: RunnerOptions,
    in_worker: bool,
) -> _UnitResult:
    """Tune, fit and predict one (repetition, outer fold), for every mask."""
    t0 = time.perf_counter()
    if in_worker:
        torch.set_num_threads(int(options.threads_per_worker))
    if plan.checkpoint_dir is not None and not plan.resume:
        shutil.rmtree(plan.checkpoint_dir, ignore_errors=True)
    unit = _UnitData(data, plan, options, bool(arm.uses_proteomics))
    params_by_group: dict[str, dict[str, Any]] = {}
    results: list[MaskResult] = []
    n_resumed = 0
    n_tuned = 0
    for mask_id in plan.mask_ids:
        cached = _load_mask(plan, mask_id)
        if cached is not None:
            results.append(cached)
            n_resumed += 1
            continue
        bound = _bind(arm, mask_id)
        group = _tuning_group(arm, mask_id)
        if group not in params_by_group:
            params_by_group[group], ran = _tune(bound, group, unit, plan, options)
            n_tuned += int(ran)
        result = _run_mask(bound, mask_id, params_by_group[group], unit, plan, options)
        _save_mask(plan, result)
        results.append(result)
    n_modified = unit.n_modified()
    if n_modified:
        if plan.checkpoint_dir is not None:
            shutil.rmtree(plan.checkpoint_dir, ignore_errors=True)
        raise RuntimeError(
            f"Arm {arm.name!r} modified {n_modified} FoldData objects in place "
            f"(rep {plan.rep}, outer fold {plan.outer}). Fold data are shared by "
            "every mask and seed of the fold and must be treated as read-only."
        )
    return _UnitResult(
        rep=plan.rep,
        outer=plan.outer,
        masks=results,
        n_resumed=n_resumed,
        n_tuned=n_tuned,
        seconds=time.perf_counter() - t0,
        seconds_preprocess=unit.seconds_preprocess,
    )


# -----------------------------------------------------------------------------
# Reading and checking a store.
# -----------------------------------------------------------------------------


def read_predictions(store: PredictionStore, name: str) -> pd.DataFrame:
    """Outer test predictions of a store (long format)."""
    return pd.read_parquet(store.predictions_path(name), engine="pyarrow")


def read_inner_predictions(store: PredictionStore, name: str) -> pd.DataFrame:
    """Inner validation predictions of a store (long format)."""
    return pd.read_parquet(store.inner_path(name), engine="pyarrow")


def outer_fold_data(
    data: CohortData,
    splits_by_rep: Mapping[int, Sequence[Mapping[str, Any]]],
    rep: int,
    outer: int,
    options: RunnerOptions,
) -> tuple[FoldData, FoldData]:
    """``(train, test)`` of one outer fold, built exactly as the runner builds it.

    For evaluation steps that run after an arm's store is written and need
    the test outcomes, such as the permutation importance of TabPFN: the
    proteome is preprocessed on the train RIDs by the fold pipeline (with
    ``options.remove_pc1`` and the fold cache), and the outcomes and C_i come
    from ``data``. The test fold carries its outcomes: never fit on it.

    Args:
        data: Cohort data (:func:`load_cohort_data`).
        splits_by_rep: ``{rep: [outer fold dicts]}`` (:func:`load_repeated_splits`).
        rep: Repetition.
        outer: Outer fold.
        options: Runner options (the fold cache and ``remove_pc1``).

    Raises:
        ValueError: If the repetition or fold is not in the splits, or the
            splits fail the runner's checks.
    """
    if rep not in splits_by_rep:
        raise ValueError(f"Repetition {rep} is not in the splits.")
    plans = _unit_plans(
        splits_by_rep,
        [rep],
        [outer],
        {rep: (NO_MASK,)},
        (),
        data,
        options,
        "",
        None,
        False,
    )
    unit = _UnitData(data, plans[0], options, data.proteome is not None)
    return unit.outer()


def read_fold_table(store: PredictionStore, name: str) -> pd.DataFrame:
    """Per-fold table of a store.

    Only an empty cell is read as missing (a metric that could not be
    estimated), so no ``mask_id`` is ever taken for a missing value.
    """
    return pd.read_csv(
        store.fold_table_path(name),
        dtype={"mask_id": str, "params": str},
        keep_default_na=False,
        na_values=[""],
    )


def cw_from_fold_table(table: pd.DataFrame) -> float:
    """C_w = Σ concordant / Σ comparable over the rows of a fold table.

    Pass the rows of one arm and one mask (any set of repetitions).
    """
    n_comparable = float(table["n_comparable"].sum())
    if n_comparable <= 0:
        raise NoComparablePairException("The fold table has no comparable pair.")
    return float(table["n_concordant"].sum()) / n_comparable


def cw_from_predictions(predictions: pd.DataFrame, labels: pd.DataFrame) -> float:
    """C_w recomputed from stored predictions and the patients' labels.

    Args:
        predictions: Rows of one mask and one seed (normally ``seed == -1``).
        labels: Index ``RID`` with ``time`` and ``event`` (``CohortData.labels``).

    Returns:
        C_w with pairs formed inside each (repetition, outer fold).
    """
    table = _counts_from_predictions(predictions, labels)
    return cw_from_fold_table(table)


def _counts_from_predictions(
    predictions: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    """Pair counts per (rep, outer_fold) of one mask and seed."""
    if predictions.empty:
        raise ValueError("No predictions to score (expected the seed = -1 rows).")
    n_missing = int((~predictions["RID"].isin(labels.index)).sum())
    if n_missing:
        raise ValueError(f"{n_missing} predictions are for patients without labels.")
    n_repeated = int(predictions.duplicated(["rep", "outer_fold", "RID"]).sum())
    if n_repeated:
        raise ValueError(
            f"{n_repeated} predictions repeat a patient inside a fold: pass the "
            "rows of one mask and one seed."
        )
    rows = labels.loc[predictions["RID"].to_numpy()]
    folds = predictions["rep"].to_numpy() * 1000 + predictions["outer_fold"].to_numpy()
    table = concordance_by_fold(
        rows["time"].to_numpy(dtype=np.float64),
        rows["event"].to_numpy(dtype=np.bool_),
        predictions["risk"].to_numpy(dtype=np.float64),
        folds,
    )
    table["rep"] = table["fold"] // 1000
    table["outer_fold"] = table["fold"] % 1000
    return table


def verify_store(
    store: PredictionStore, name: str, labels: pd.DataFrame
) -> pd.DataFrame:
    """Check that the fold table and the predictions tell the same C_w.

    Recomputes Harrell's pair counts of every (repetition, outer fold, mask)
    from the stored ``seed == -1`` predictions and compares them with the fold
    table read back from disk; then compares C_w per mask and repetition.

    Args:
        store: The store.
        name: Store name (the arm, or the arm plus a variant).
        labels: Index ``RID`` with ``time`` and ``event``.

    Returns:
        One row per mask and repetition, plus ``rep == 0`` for all the
        repetitions of the store together: ``n_folds``, ``c_w_table`` and
        ``c_w_predictions``.

    Raises:
        RuntimeError: If a count or a C_w differs (beyond :data:`CW_TOL`), or
            the two files do not hold the same folds.
    """
    table = read_fold_table(store, name)
    predictions = read_predictions(store, name)
    averaged = predictions[predictions["seed"] == SEED_AVERAGE]
    rows: list[dict[str, Any]] = []
    for mask_id, mask_table in table.groupby("mask_id", sort=True):
        recomputed = _counts_from_predictions(
            averaged[averaged["mask_id"] == mask_id], labels
        )
        merged = mask_table.merge(
            recomputed, on=["rep", "outer_fold"], how="outer", suffixes=("", "_pred")
        )
        if merged[["n_comparable", "n_comparable_pred"]].isna().to_numpy().any():
            raise RuntimeError(
                f"Store {name!r}, mask {mask_id!r}: the fold table and the "
                "predictions do not hold the same folds."
            )
        gap_pairs = (merged["n_comparable"] - merged["n_comparable_pred"]).abs().max()
        gap_conc = (merged["n_concordant"] - merged["n_concordant_pred"]).abs().max()
        if gap_pairs > 0 or gap_conc > 1e-9:
            raise RuntimeError(
                f"Store {name!r}, mask {mask_id!r}: pair counts of the fold table "
                "differ from those recomputed from the predictions."
            )
        groups: list[tuple[int, pd.DataFrame]] = [(0, merged)]
        groups += [(int(r), g) for r, g in merged.groupby("rep", sort=True)]
        for rep, group in groups:
            c_table = cw_from_fold_table(group)
            c_pred = float(group["n_concordant_pred"].sum()) / float(
                group["n_comparable_pred"].sum()
            )
            if abs(c_table - c_pred) > CW_TOL:
                raise RuntimeError(
                    f"Store {name!r}, mask {mask_id!r}, rep {rep}: C_w from the "
                    f"fold table ({c_table!r}) != from the predictions ({c_pred!r})."
                )
            rows.append(
                {
                    "mask_id": str(mask_id),
                    "rep": rep,
                    "n_folds": int(len(group)),
                    "c_w_table": c_table,
                    "c_w_predictions": c_pred,
                }
            )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Writing the store.
# -----------------------------------------------------------------------------


def _existing_meta(store: PredictionStore, name: str) -> dict[str, Any] | None:
    path = store.meta_path(name)
    if not path.exists():
        return None
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _artifact_files(store: PredictionStore, name: str) -> dict[str, Path]:
    """The artifact tables of store ``name``, by key (``<name>__<key>.parquet``).

    An artifact key never contains ``__`` (checked when an arm returns it), so
    the artifacts of a variant's store ``<arm>__<variant>`` (files
    ``<arm>__<variant>__<key>.parquet``) are never taken for artifacts of the
    store ``<arm>``, and rewriting one store cannot touch the other's files.
    """
    artifact_dir = Path(store.predictions_dir) / "artifacts"
    if not artifact_dir.exists():
        return {}
    prefix = f"{name}{ARTIFACT_SEPARATOR}"
    files: dict[str, Path] = {}
    for path in sorted(artifact_dir.glob(f"{prefix}*.parquet")):
        key = path.stem[len(prefix) :]
        if key and ARTIFACT_SEPARATOR not in key:
            files[key] = path
    return files


def _store_files(store: PredictionStore, name: str) -> list[Path]:
    files = [
        store.predictions_path(name),
        store.inner_path(name),
        store.fold_table_path(name),
        store.meta_path(name),
    ]
    files += list(_artifact_files(store, name).values())
    return files


def _check_compatible(
    store: PredictionStore, name: str, identity: Mapping[str, Any], mode: Mode
) -> None:
    """Refuse to merge into a store produced by another configuration."""
    if mode == "replace":
        return
    meta = _existing_meta(store, name)
    if meta is None:
        orphans = [p.name for p in _store_files(store, name) if p.exists()]
        if orphans:
            raise ValueError(
                f"Store {name!r} has files but no metadata ({orphans}); use "
                "mode='replace' or remove them."
            )
        return
    previous = meta.get("identity", {})
    changed = sorted(
        k for k in set(previous) | set(identity) if previous.get(k) != identity.get(k)
    )
    if changed:
        raise ValueError(
            f"Store {name!r} was written with another configuration (fields that "
            f"differ: {changed}). Merging would mix them: use mode='replace' or "
            "another store_name."
        )


def _merge(
    existing: pd.DataFrame | None,
    new: pd.DataFrame,
    computed: pd.MultiIndex,
    sort_by: Sequence[str],
) -> pd.DataFrame:
    """Drop the existing rows of the recomputed folds, append and sort."""
    frames = [new]
    if existing is not None and not existing.empty:
        keys = pd.MultiIndex.from_frame(existing[list(FOLD_KEYS)])
        frames.insert(0, existing.loc[~keys.isin(computed)])
    frames = [f for f in frames if not f.empty]
    if not frames:
        return new
    merged = pd.concat(frames, ignore_index=True)
    return merged.sort_values(list(sort_by), kind="mergesort").reset_index(drop=True)


def _typed(frame: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in keys:
        out[column] = out[column].astype(str if column == "mask_id" else np.int64)
    for column in out.columns:
        if column == "risk" or column.startswith(SURV_PREFIX):
            out[column] = out[column].astype(np.float64)
    surv = sorted((c for c in out.columns if c.startswith(SURV_PREFIX)), key=surv_days)
    rest = [c for c in out.columns if not c.startswith(SURV_PREFIX)]
    return out[rest + surv]


def _read_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path, engine="pyarrow") if path.exists() else None


def _write_store(
    store: PredictionStore,
    name: str,
    results: Sequence[_UnitResult],
    meta: dict[str, Any],
    mode: Mode,
) -> dict[str, str]:
    """Merge the run into the store files; returns their sha256."""
    pred_frames: list[pd.DataFrame] = []
    inner_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    artifact_frames: dict[str, list[pd.DataFrame]] = {}
    for unit in results:
        for mask in unit.masks:
            tags = {"rep": unit.rep, "outer_fold": unit.outer, "mask_id": mask.mask_id}
            pred_frames.append(mask.predictions.assign(**tags))
            if not mask.inner.empty:
                inner_frames.append(mask.inner.assign(**tags))
            fold_rows.append(
                {"rep": unit.rep, "outer_fold": unit.outer, **mask.fold_row}
            )
            for key, table in mask.artifacts.items():
                artifact_frames.setdefault(key, []).append(table.assign(**tags))

    fold_table = pd.DataFrame(fold_rows)[list(FOLD_TABLE_COLUMNS)]
    computed = pd.MultiIndex.from_frame(fold_table[list(FOLD_KEYS)].astype(object))
    merge = mode == "merge"
    if not merge:
        for path in _store_files(store, name):
            path.unlink(missing_ok=True)

    def lead(frame: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
        return frame[list(keys) + [c for c in frame.columns if c not in keys]]

    predictions = _typed(
        lead(pd.concat(pred_frames, ignore_index=True), PREDICTION_KEYS),
        PREDICTION_KEYS,
    )
    predictions = _merge(
        _read_if_exists(store.predictions_path(name)) if merge else None,
        predictions,
        computed,
        PREDICTION_KEYS,
    )
    _atomic_write_parquet(
        _typed(predictions, PREDICTION_KEYS), store.predictions_path(name)
    )

    inner_new = (
        _typed(lead(pd.concat(inner_frames, ignore_index=True), INNER_KEYS), INNER_KEYS)
        if inner_frames
        else pd.DataFrame(columns=[*INNER_KEYS, "risk"])
    )
    inner = _merge(
        _read_if_exists(store.inner_path(name)) if merge else None,
        inner_new,
        computed,
        INNER_KEYS,
    )
    if inner.empty:
        store.inner_path(name).unlink(missing_ok=True)
    else:
        _atomic_write_parquet(_typed(inner, INNER_KEYS), store.inner_path(name))

    old_keys = set(_artifact_files(store, name))
    for key in sorted(old_keys | set(artifact_frames)):
        path = store.artifact_path(name, key)
        new = (
            lead(pd.concat(artifact_frames[key], ignore_index=True), ARTIFACT_KEYS)
            if key in artifact_frames
            else pd.DataFrame(columns=list(ARTIFACT_KEYS))
        )
        if not new.empty:
            new["mask_id"] = new["mask_id"].astype(str)
        table = _merge(
            _read_if_exists(path) if merge else None, new, computed, ARTIFACT_KEYS
        )
        if table.empty:
            path.unlink(missing_ok=True)
        else:
            _atomic_write_parquet(table, path)

    old_table = None
    if merge and store.fold_table_path(name).exists():
        old_table = read_fold_table(store, name)
    fold_table = _merge(old_table, fold_table, computed, FOLD_KEYS)
    fold_table["mask_id"] = fold_table["mask_id"].astype(str)
    _atomic_write_bytes(
        store.fold_table_path(name),
        fold_table[list(FOLD_TABLE_COLUMNS)]
        .to_csv(index=False, lineterminator="\n")
        .encode("utf-8"),
    )

    hashes = {
        "predictions": file_sha256(store.predictions_path(name)),
        "fold_table": file_sha256(store.fold_table_path(name)),
    }
    if store.inner_path(name).exists():
        hashes["inner"] = file_sha256(store.inner_path(name))
    for key in sorted(old_keys | set(artifact_frames)):
        path = store.artifact_path(name, key)
        if path.exists():
            hashes[f"artifact:{key}"] = file_sha256(path)
    meta = {**meta, "files": hashes}
    _atomic_write_bytes(
        store.meta_path(name),
        (
            json.dumps(meta, indent=2, sort_keys=True, default=_json_default) + "\n"
        ).encode("utf-8"),
    )
    return hashes


# -----------------------------------------------------------------------------
# The runner.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSummary:
    """What a call to :func:`run_nested_cv` did (aggregates only).

    Attributes:
        arm: Arm name.
        store_name: Name of the store files.
        n_units: (Repetition, outer fold) units of the call.
        n_masks: Mask fits of the call (units × masks).
        n_resumed: Mask fits read from a checkpoint instead of computed.
        n_tune_calls: Calls to :meth:`Arm.tune`.
        n_nan: Fold-table rows of the call with a NaN, per metric.
        seconds: Wall time of the call.
        seconds_units: Sum of the units' wall times (CPU-side cost).
        seconds_preprocess: Of which, in the fold pipeline.
        paths: The store files written.
        sha256: Their sha256.
        c_w: :func:`verify_store` output for the whole store after the call.
    """

    arm: str
    store_name: str
    n_units: int
    n_masks: int
    n_resumed: int
    n_tune_calls: int
    n_nan: dict[str, int]
    seconds: float
    seconds_units: float
    seconds_preprocess: float
    paths: dict[str, Path]
    sha256: dict[str, str]
    c_w: pd.DataFrame


def format_run_summary(summary: RunSummary) -> str:
    """A log block for a :class:`RunSummary` (aggregates only, no RIDs)."""
    lines = [
        f"Arm {summary.arm!r} -> store {summary.store_name!r}",
        f"  units (repetition x outer fold): {summary.n_units}",
        f"  mask fits: {summary.n_masks} ({summary.n_resumed} from checkpoints); "
        f"tune calls: {summary.n_tune_calls}",
        f"  wall time {summary.seconds:.1f} s; units {summary.seconds_units:.1f} s, "
        f"of which fold pipeline {summary.seconds_preprocess:.1f} s",
        "  fold-table rows of this call with NaN: "
        + ", ".join(f"{k}={v}" for k, v in summary.n_nan.items()),
    ]
    for key, path in summary.paths.items():
        lines.append(f"  {key}: {path} sha256 {summary.sha256.get(key, 'n/a')}")
    lines.append(
        "  C_w, fold table = predictions (store check), rep 0 = all repetitions:"
    )
    for row in summary.c_w.itertuples(index=False):
        lines.append(
            f"    mask {row.mask_id:<16} rep {row.rep}: {row.n_folds:>2} folds, "
            f"C_w {row.c_w_table:.6f}"
        )
    return "\n".join(lines) + "\n"


def _masks_by_rep(
    mask_ids: Sequence[str] | Mapping[int, Sequence[str]], reps: Sequence[int]
) -> dict[int, tuple[str, ...]]:
    if isinstance(mask_ids, Mapping):
        missing = [r for r in reps if r not in mask_ids]
        if missing:
            raise ValueError(f"mask_ids has no entry for repetitions {missing}.")
        out = {r: tuple(str(m) for m in mask_ids[r]) for r in reps}
    else:
        if isinstance(mask_ids, str):
            raise TypeError("mask_ids must be a sequence of ids, not one string.")
        out = {r: tuple(str(m) for m in mask_ids) for r in reps}
    for rep, masks in out.items():
        if not masks:
            raise ValueError(f"Repetition {rep} has no mask_id.")
        if len(set(masks)) != len(masks):
            raise ValueError(f"Repetition {rep} repeats a mask_id.")
        for mask in masks:
            _check_name(mask, "mask_id")
    return out


def _unit_plans(
    splits_by_rep: Mapping[int, Sequence[Mapping[str, Any]]],
    reps: Sequence[int],
    outer_folds: Sequence[int] | None,
    masks: Mapping[int, tuple[str, ...]],
    seeds: tuple[int, ...],
    data: CohortData,
    options: RunnerOptions,
    run_key: str,
    checkpoint_dir: Path | None,
    resume: bool,
) -> list[_UnitPlan]:
    known = set(data.labels.index)
    plans: list[_UnitPlan] = []
    for rep in reps:
        for fold in splits_by_rep[rep]:
            outer = int(fold["outer_fold"])
            if outer_folds is not None and outer not in outer_folds:
                continue
            train = tuple(int(r) for r in fold["train_rids"])
            test = tuple(int(r) for r in fold["test_rids"])
            where = f"repetition {rep}, outer fold {outer}"
            if len(fold.get("val_rids", ())) != 0:
                raise ValueError(
                    f"{where}: val_rids must be empty (tuning uses the inner folds)."
                )
            if not train or not test:
                raise ValueError(f"{where}: empty train or test fold.")
            if len(set(train)) != len(train) or len(set(test)) != len(test):
                raise ValueError(f"{where}: repeated RIDs.")
            if set(train) & set(test):
                raise ValueError(
                    f"{where}: {len(set(train) & set(test))} patients are in both "
                    "train and test."
                )
            n_unknown = len((set(train) | set(test)) - known)
            if n_unknown:
                raise ValueError(
                    f"{where}: {n_unknown} RIDs are not in the cohort data."
                )
            inner: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
            for j, inner_fold in enumerate(fold["inner_folds"]):
                itrain = tuple(int(r) for r in inner_fold["train_rids"])
                ival = tuple(int(r) for r in inner_fold["val_rids"])
                if set(itrain) & set(ival) or not (set(itrain) | set(ival)) <= set(
                    train
                ):
                    raise ValueError(
                        f"{where}, inner fold {j}: the inner folds must split the "
                        "outer train fold (never the test)."
                    )
                if not itrain or not ival:
                    raise ValueError(f"{where}, inner fold {j}: empty side.")
                inner.append((itrain, ival))
            if not inner:
                raise ValueError(f"{where}: no inner folds.")
            if options.store_inner is True:
                inner_masks = frozenset(masks[rep])
            elif options.store_inner is False:
                inner_masks = frozenset()
            else:
                inner_masks = frozenset(options.store_inner) & frozenset(masks[rep])
            plans.append(
                _UnitPlan(
                    rep=int(rep),
                    outer=outer,
                    train_rids=train,
                    test_rids=test,
                    inner_rids=tuple(inner),
                    mask_ids=masks[rep],
                    inner_mask_ids=inner_masks,
                    seeds=seeds,
                    run_key=run_key,
                    checkpoint_dir=(
                        None
                        if checkpoint_dir is None
                        else checkpoint_dir / f"rep{int(rep)}_outer{outer}"
                    ),
                    resume=resume,
                )
            )
    if not plans:
        raise ValueError("No (repetition, outer fold) to run.")
    return plans


def _execute(
    arm: Arm,
    data: CohortData,
    plans: Sequence[_UnitPlan],
    options: RunnerOptions,
    n_jobs: int,
) -> Iterator[_UnitResult]:
    if n_jobs == 1:
        for plan in plans:
            yield _run_unit(arm, data, plan, options, False)
        return
    # loky workers: BLAS/OpenMP threads capped by joblib, torch inside the
    # worker. `max_nbytes=None` keeps arrays as ordinary (writable) copies
    # instead of read-only memory maps.
    with joblib.parallel_config(
        backend="loky", inner_max_num_threads=int(options.threads_per_worker)
    ):
        parallel = joblib.Parallel(
            n_jobs=n_jobs, max_nbytes=None, return_as="generator_unordered"
        )
        yield from parallel(
            joblib.delayed(_run_unit)(arm, data, plan, options, True) for plan in plans
        )


def run_nested_cv(
    arm: Arm,
    splits_by_rep: Mapping[int, Sequence[Mapping[str, Any]]],
    reps: Sequence[int],
    *,
    data: CohortData,
    store: PredictionStore,
    options: RunnerOptions,
    mask_ids: Sequence[str] | Mapping[int, Sequence[str]] = (NO_MASK,),
    seeds: Sequence[int] | None = None,
    n_jobs: int = 1,
    outer_folds: Sequence[int] | None = None,
    store_name: str | None = None,
    mode: Mode = "merge",
    resume: bool = False,
) -> RunSummary:
    """Run one arm through the repeated nested CV and write its store.

    For every requested (repetition, outer fold): tune on the inner folds
    (once per tuning group), refit on the outer train fold for every mask and
    seed, predict the outer test fold, score it, and (unless disabled) predict
    the inner validation folds with the chosen hyperparameters. Units are
    independent, so the result does not depend on ``n_jobs``.

    Args:
        arm: The arm (see :class:`Arm`).
        splits_by_rep: Repetition → outer folds
            (:func:`tfm.data.repeated_splits.load_repeated_splits`).
        reps: Repetitions to run.
        data: The cohort (:func:`load_cohort_data` or
            :func:`make_cohort_data`).
        store: Where to write.
        options: How to compute (:func:`runner_options_from_config`).
        mask_ids: Masks to run, or repetition → masks when they differ by
            repetition. ``("none",)`` for arms without masks.
        seeds: Model seeds (non-negative); the stored ``seed == -1`` rows are
            their mean within each mask. ``None`` for a deterministic arm:
            one fit with ``seed = -1``.
        n_jobs: Worker processes over (repetition, outer fold); 1 runs in
            this process.
        outer_folds: Restrict to these outer folds (smoke runs).
        store_name: File name of the store; default ``arm.name``. Use
            ``"<arm>__<variant>"`` for sensitivities.
        mode: ``"merge"`` replaces the folds and masks of this call inside an
            existing store of the same configuration and keeps the rest;
            ``"replace"`` discards the existing store.
        resume: Reuse the finished masks of an interrupted call with the same
            configuration (needs ``store.checkpoint_root`` and an arm that
            declares ``config``).

    Returns:
        A :class:`RunSummary`; ``summary.c_w`` holds the store check.

    Raises:
        G0NotPassedError: Proteomic arm on the real cohort with G0 closed.
        ValueError: Inconsistent arguments or splits, or a store written with
            another configuration.
        RuntimeError: If the written store fails :func:`verify_store`, or an
            arm modified its fold data.
    """
    t_start = time.perf_counter()
    if not isinstance(arm, Arm):
        raise TypeError("arm does not implement the Arm protocol.")
    arm_name = _check_name(str(arm.name), "arm name")
    name = _check_name(arm_name if store_name is None else store_name, "store name")

    # Gate G0 first: nothing is computed or written for a blocked arm.
    if arm.uses_proteomics and data.real and not (data.gate and data.gate.open):
        reason = "no gate was read" if data.gate is None else data.gate.reason
        raise G0NotPassedError(
            f"Arm {arm_name!r} uses the proteome and Gate G0 is closed ({reason}). "
            "No model with proteomic inputs is fitted on the real cohort before "
            "the preregistration is registered (ADR-0017, ADR-0028)."
        )
    if arm.uses_proteomics and data.proteome is None:
        raise ValueError(f"Arm {arm_name!r} uses the proteome but the data have none.")
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1.")
    rep_list = [int(r) for r in reps]
    if not rep_list or len(set(rep_list)) != len(rep_list):
        raise ValueError("reps must be a non-empty list without repeats.")
    unknown = [r for r in rep_list if r not in splits_by_rep]
    if unknown:
        raise ValueError(f"Repetitions {unknown} are not in splits_by_rep.")
    seed_tuple = tuple(int(s) for s in (seeds or ()))
    if any(s < 0 for s in seed_tuple) or len(set(seed_tuple)) != len(seed_tuple):
        raise ValueError("seeds must be non-negative and distinct.")
    masks = _masks_by_rep(mask_ids, rep_list)

    arm_config = getattr(arm, "config", None)
    config_json = None if arm_config is None else _to_json(dict(arm_config))
    identity: dict[str, Any] = {
        "arm": arm_name,
        "runner_version": RUNNER_VERSION,
        "arm_config_sha256": None if config_json is None else _sha256_text(config_json),
        "data_fingerprint": data.fingerprint,
        "seeds": list(seed_tuple),
        **options.identity(),
    }
    _check_compatible(store, name, identity, mode)
    checkpoint_dir = store.checkpoint_dir(name)
    if resume and checkpoint_dir is None:
        raise ValueError("resume=True needs a store with a checkpoint_root.")
    if resume and arm_config is None:
        raise ValueError(
            f"resume=True needs arm {arm_name!r} to declare `config`, so that a "
            "checkpoint of another configuration is never reused."
        )
    run_key = _sha256_text(_to_json(identity))
    plans = _unit_plans(
        splits_by_rep,
        rep_list,
        outer_folds,
        masks,
        seed_tuple,
        data,
        options,
        run_key,
        checkpoint_dir,
        resume,
    )
    logger.info(
        "run_nested_cv: arm %r, %d units, %d mask fits, %d seeds, n_jobs=%d.",
        arm_name,
        len(plans),
        sum(len(p.mask_ids) for p in plans),
        len(seed_tuple),
        n_jobs,
    )

    results: list[_UnitResult] = []
    for done in _execute(arm, data, plans, options, n_jobs):
        results.append(done)
        logger.info(
            "  unit %d/%d done: rep %d, outer fold %d, %d masks (%d resumed), %.1f s.",
            len(results),
            len(plans),
            done.rep,
            done.outer,
            len(done.masks),
            done.n_resumed,
            done.seconds,
        )
    results.sort(key=lambda u: (u.rep, u.outer))

    meta: dict[str, Any] = {
        "store_name": name,
        "identity": identity,
        "arm_config": None if config_json is None else json.loads(config_json),
    }
    hashes = _write_store(store, name, results, meta, mode)
    c_w = verify_store(store, name, data.labels)
    # The store is written and checked: this call's checkpoints are obsolete.
    # Those of other calls (other repetitions still running) are left alone.
    for plan in plans:
        if plan.checkpoint_dir is not None:
            shutil.rmtree(plan.checkpoint_dir, ignore_errors=True)
    if checkpoint_dir is not None and checkpoint_dir.exists():
        if not any(checkpoint_dir.iterdir()):
            checkpoint_dir.rmdir()

    fold_rows = [mask.fold_row for unit in results for mask in unit.masks]
    n_nan = {
        column: sum(bool(np.isnan(row[column])) for row in fold_rows)
        for column in ("c_harrell", "uno_c", *AUC_COLUMNS)
    }
    if any(n_nan.values()):
        logger.warning(
            "Fold-table metrics that could not be estimated (NaN rows): %s.", n_nan
        )
    paths: dict[str, Path] = {
        "predictions": store.predictions_path(name),
        "fold_table": store.fold_table_path(name),
    }
    if "inner" in hashes:
        paths["inner"] = store.inner_path(name)
    for key in hashes:
        if key.startswith("artifact:"):
            paths[key] = store.artifact_path(name, key.split(":", 1)[1])
    summary = RunSummary(
        arm=arm_name,
        store_name=name,
        n_units=len(results),
        n_masks=sum(len(u.masks) for u in results),
        n_resumed=sum(u.n_resumed for u in results),
        n_tune_calls=sum(u.n_tuned for u in results),
        n_nan=n_nan,
        seconds=time.perf_counter() - t_start,
        seconds_units=sum(u.seconds for u in results),
        seconds_preprocess=sum(u.seconds_preprocess for u in results),
        paths=paths,
        sha256=hashes,
        c_w=c_w,
    )
    logger.info("run_nested_cv: arm %r done in %.1f s.", arm_name, summary.seconds)
    return summary
