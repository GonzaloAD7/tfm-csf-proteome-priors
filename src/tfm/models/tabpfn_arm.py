"""TabPFN on the interval table: the arm ``tabpfn_interval``.

The pretrained arm (ADR-0023): a TabPFN classifier on the pooled interval
table (:mod:`tfm.models.tabpfn_survival`), with t_k (years) as column 0 and
``time_first`` feature subsampling, so that every ensemble member sees t_k.
Five configurations compete in each outer fold, as
a grid chosen by the mean inner C-index of r̂ (ties go to the earlier one):

* TabPFN-3.5 on the 7,005 proteins of the fold pipeline;
* RealTabPFN-2.5 on the k ∈ {250, 500, 1,000, 2,000} proteins with the largest
  univariate Cox |Wald z| on the train fold.

The weights, ensemble sizes, subsampling and precision are the pinned values
of ``configs/model/tabpfn.yaml``. Boundaries, preselection and table rows come
from each fit's own train fold through
:func:`tfm.models.interval_arms.prepare_interval_fold`, exactly as for the two
comparators (:mod:`tfm.models.interval_arms`), and the fitted model keeps its
boundaries, so the
blinded test fold only brings its proteome. Ŝ(t_k | x) = 1 − max_{l ≤ k}
p̂(x, t_l) and r̂ = mean over k of 1 − Ŝ(t_k | x); survival is also stored at
730 and 1,095 days as 1 − p̂(x, t), unclipped, as for ``hgb_interval``.

**Checks of every fit.** t_k must be typed numerical
(:class:`TimeColumnNotNumericalError` otherwise: plan B of ADR-0023 item 9 is
decided through an ADR, never by the code); the share of members that see t_k
and the monotone clip fraction are recorded; every fit and predict runs
inside :func:`tfm.models.tabpfn_local.block_network`, so a network attempt
raises. On a GPU, torch's deterministic mode warns instead of raising, as in
the feasibility benchmark, whose repeated runs showed identical probabilities
on ``mps``.

**Two savings that do not change any prediction.**

* One ``predict_proba`` call per fitted model and test fold: the boundaries and
  the extra survival horizons are predicted together and memoized, so
  ``predict_risk`` and ``predict_survival`` do not run TabPFN twice (for
  TabPFN the forward pass on the test rows is most of the cost).
* The runner stores inner-fold predictions by refitting the chosen
  configuration on each inner train fold. Those are the tuning's
  own fits: same train fold, configuration and seed, and TabPFN is
  deterministic for a fixed seed. With ``reuse_tuning_fits`` the arm keeps, for
  the outer fold being tuned, the inner-validation probabilities of every
  tuning fit (never the model) and serves them instead of refitting, after
  checking that the inner train fold is the same one (its RIDs and proteome).
  This saves 75 fits over the 25 outer folds.

**Permutation importance** (:func:`permutation_importance`, repetition 1): the
chosen configuration is refitted on the outer train fold with
``fit_mode="fit_with_cache"`` (the train context is cached, so each permuted
prediction runs only the test rows) and ``kv_cache_precision="auto"`` (the
TabPFN-3.x default quantizes the cache to int8 and changes the
predictions). Its baseline risk is compared with the
arm's stored risk for the same fold (the cached and uncached predictions must
agree); then each of the 500 proteins with the largest |z| of the fold's
preselection is permuted among the test patients and the drop in Harrell's C
recorded. A protein outside the configuration's features has importance 0 by
construction and is not predicted.

The classifier is built by a :class:`ClassifierFactory`; the default one,
:class:`TabPFNFactory`, configures ``tabpfn`` offline, checks the weights'
sha256 and the package version once per process, and builds through
:func:`tfm.models.tabpfn_local.build_classifier`. Tests inject a small
deterministic factory.
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from tfm.evaluation.metrics import concordance
from tfm.models.baselines import score_alpha
from tfm.models.interval_arms import (
    IntervalFold,
    normalize_feature_options,
    option_size,
    prepare_interval_fold,
)
from tfm.models.tabpfn_local import (
    TIME_COLUMN,
    ModelSpec,
    block_network,
    build_classifier,
    column_modality,
    configure_tabpfn,
    member_column_coverage,
    verify_weights,
)
from tfm.models.tabpfn_survival import (
    N_INTERVALS,
    UnivariateCox,
    build_interval_table,
    predict_at,
    risk_from_survival,
    survival_from_probs,
)
from tfm.training.nested_cv import FoldData, InnerFold

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

#: Required modality of the time column after every fit.
REQUIRED_TIME_MODALITY: str = "numerical"
#: Stream of the importance permutations in ``SeedSequence``.
IMPORTANCE_STREAM: int = 603
#: Tolerance when matching a requested time to a predicted one (days).
_TIME_TOL: float = 1e-6

__all__ = [
    "IMPORTANCE_STREAM",
    "REQUIRED_TIME_MODALITY",
    "ClassifierFactory",
    "FitCheck",
    "ImportanceResult",
    "TabPFNConfig",
    "TabPFNFactory",
    "TabPFNIntervalArm",
    "TabPFNIntervalFit",
    "TabPFNModel",
    "TabPFNSettings",
    "TimeColumnNotNumericalError",
    "permutation_importance",
]


class TimeColumnNotNumericalError(RuntimeError):
    """t_k was not typed numerical: the condition of plan B (ADR-0023 item 9)."""


# -----------------------------------------------------------------------------
# Settings.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class TabPFNModel:
    """One pinned classifier and its ensemble settings.

    Attributes:
        key: Name in ``configs/model/tabpfn.yaml`` (``models``).
        spec: The pinned weight file.
        n_estimators: Ensemble members.
        feature_subsampling: ``time_first`` (pinned) or ``checkpoint``.
        ignore_pretraining_limits: Needed above 2,000 columns (RealTabPFN-2.5).
    """

    key: str
    spec: ModelSpec
    n_estimators: int
    feature_subsampling: str
    ignore_pretraining_limits: bool

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity)."""
        return {
            "key": self.key,
            "version": self.spec.version,
            "file": self.spec.file,
            "sha256": self.spec.sha256,
            "n_estimators": int(self.n_estimators),
            "feature_subsampling": self.feature_subsampling,
            "ignore_pretraining_limits": bool(self.ignore_pretraining_limits),
        }


@dataclass(frozen=True)
class TabPFNConfig:
    """One of the configurations searched in each outer fold.

    Attributes:
        name: Short name (``v3_5_all``, ``v2_5_k250``…).
        model: Key of its :class:`TabPFNModel`.
        option: Feature option (``all`` or the number k).
    """

    name: str
    model: str
    option: str

    def as_config(self) -> dict[str, str]:
        """JSON-serializable form."""
        return {"name": self.name, "model": self.model, "features": self.option}


@dataclass(frozen=True)
class TabPFNSettings:
    """Everything that defines ``tabpfn_interval``.

    Attributes:
        configs: The configurations, in grid order (ties go to the earlier).
        models: The pinned classifiers they use.
        weights_dir: Folder of the weight files (machine-specific; not part
            of the arm's identity, the sha256 are).
        seed: ``random_state`` of every classifier.
        device: ``cpu`` or ``mps`` (one device per arm).
        inference_precision: ``auto`` (pinned).
        allow_cpu_large_dataset: Lift tabpfn's CPU row limit.
        max_batched_estimator_rows: 0 = one forward pass per member (pinned).
        package_version: The pinned ``tabpfn`` version.
        extra_times: Survival horizons stored besides the boundaries (days).
        reuse_tuning_fits: Serve the inner-fold predictions from the tuning's
            own fits (module docstring).
        importance_fit_mode: ``fit_mode`` of the importance refit.
        kv_cache_precision: Precision of that cache (``auto``).
        keep_cache_on_device: Keep that cache on the device.
    """

    configs: tuple[TabPFNConfig, ...]
    models: tuple[TabPFNModel, ...]
    weights_dir: str
    seed: int
    device: str = "cpu"
    inference_precision: str = "auto"
    allow_cpu_large_dataset: bool = True
    max_batched_estimator_rows: int | None = 0
    package_version: str = "10.2.0"
    extra_times: tuple[float, ...] = (730.0, 1095.0)
    reuse_tuning_fits: bool = True
    importance_fit_mode: str = "fit_with_cache"
    kv_cache_precision: str = "auto"
    keep_cache_on_device: bool = True

    def __post_init__(self) -> None:
        if not self.configs:
            raise ValueError("TabPFN needs at least one configuration.")
        names = [c.name for c in self.configs]
        if len(set(names)) != len(names):
            raise ValueError("A TabPFN configuration name is repeated.")
        keys = [m.key for m in self.models]
        if len(set(keys)) != len(keys):
            raise ValueError("A TabPFN model key is repeated.")
        normalized = []
        for config in self.configs:
            if config.model not in keys:
                raise ValueError(
                    f"Configuration {config.name!r} uses the unknown model "
                    f"{config.model!r}."
                )
            option = normalize_feature_options([config.option])[0]
            normalized.append(TabPFNConfig(config.name, config.model, option))
        object.__setattr__(self, "configs", tuple(normalized))
        times = tuple(float(t) for t in self.extra_times)
        if any(not np.isfinite(t) or t <= 0 for t in times):
            raise ValueError("extra_times must be positive days.")
        object.__setattr__(self, "extra_times", times)
        if self.device not in ("cpu", "mps", "cuda"):
            raise ValueError(f"Unknown device {self.device!r}.")
        for model in self.models:
            if int(model.n_estimators) < 1:
                raise ValueError(f"{model.key}: n_estimators must be positive.")

    def model(self, key: str) -> TabPFNModel:
        """The pinned classifier of a key."""
        for model in self.models:
            if model.key == key:
                return model
        raise ValueError(f"Unknown TabPFN model {key!r}.")

    def config(self, name: str) -> TabPFNConfig:
        """The configuration of a name."""
        for config in self.configs:
            if config.name == name:
                return config
        raise ValueError(f"Unknown TabPFN configuration {name!r}.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (the arm's identity in the store)."""
        return {
            "configs": [c.as_config() for c in self.configs],
            "models": [m.as_config() for m in self.models],
            "seed": int(self.seed),
            "device": self.device,
            "inference_precision": self.inference_precision,
            "allow_cpu_large_dataset": bool(self.allow_cpu_large_dataset),
            "max_batched_estimator_rows": self.max_batched_estimator_rows,
            "package_version": self.package_version,
            "extra_times": list(self.extra_times),
            "reuse_tuning_fits": bool(self.reuse_tuning_fits),
        }

    @classmethod
    def from_config(
        cls,
        model_cfg: Mapping[str, Any],
        *,
        extra_times: Sequence[float] = (730.0, 1095.0),
        weights_dir: str | None = None,
    ) -> TabPFNSettings:
        """Settings from ``configs/model/tabpfn.yaml`` (the ``model`` node).

        Args:
            model_cfg: The composed model config (keys ``models``, ``arm``,
                ``seed``, ``device``, ``permutation_importance``…).
            extra_times: Survival horizons besides the boundaries (days).
            weights_dir: Override of ``model_cfg.weights_dir``.
        """
        models = tuple(
            TabPFNModel(
                key=str(key),
                spec=ModelSpec(
                    key=str(key),
                    version=str(block["version"]),
                    file=str(block["file"]),
                    sha256=str(block["sha256"]),
                ),
                n_estimators=int(block["n_estimators"]),
                feature_subsampling=str(block["feature_subsampling"]),
                ignore_pretraining_limits=bool(block["ignore_pretraining_limits"]),
            )
            for key, block in model_cfg["models"].items()
        )
        arm = model_cfg["arm"]
        configs = tuple(
            TabPFNConfig(
                name=str(c["name"]), model=str(c["model"]), option=str(c["features"])
            )
            for c in arm["configs"]
        )
        importance = model_cfg["permutation_importance"]
        batched = model_cfg.get("max_batched_estimator_rows")
        return cls(
            configs=configs,
            models=models,
            weights_dir=str(
                model_cfg["weights_dir"] if weights_dir is None else weights_dir
            ),
            seed=int(model_cfg["seed"]),
            device=str(model_cfg["device"]),
            inference_precision=str(model_cfg["inference_precision"]),
            allow_cpu_large_dataset=bool(model_cfg["allow_cpu_large_dataset"]),
            max_batched_estimator_rows=None if batched is None else int(batched),
            package_version=str(model_cfg["package_version"]),
            extra_times=tuple(float(t) for t in extra_times),
            reuse_tuning_fits=bool(arm["reuse_tuning_fits"]),
            importance_fit_mode=str(importance["fit_mode"]),
            kv_cache_precision=str(importance["kv_cache_precision"]),
            keep_cache_on_device=bool(importance["keep_cache_on_device"]),
        )


# -----------------------------------------------------------------------------
# Classifier factories.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FitCheck:
    """What a fitted classifier reports about the time column."""

    time_modality: str
    n_members: int
    members_seeing_time: int


class ClassifierFactory(Protocol):
    """Builds the classifiers of the arm (TabPFN, or a stand-in in tests)."""

    identity: str

    def prepare(self) -> dict[str, str]:
        """Set the environment up once per process; the weight digests."""
        ...

    def build(self, model: TabPFNModel, *, fit_mode: str | None = None) -> Any:
        """An unfitted classifier with ``fit``, ``predict_proba``, ``classes_``."""
        ...

    def check(self, clf: Any, n_columns: int) -> FitCheck:
        """Inspect a fitted classifier (time column modality and coverage)."""
        ...

    def context(self) -> contextlib.AbstractContextManager[Any]:
        """Context of every fit and predict."""
        ...

    def release(self) -> None:
        """Free device memory after a classifier is dropped."""
        ...

    def memory_gb(self) -> float | None:
        """Device memory held now (GB), where the device reports it."""
        ...


_PREPARED: dict[str, dict[str, str]] = {}


class TabPFNFactory:
    """The real classifiers: pinned weights, offline, on the arm's device.

    Args:
        settings: The arm's settings.
    """

    identity: str = "tabpfn_local"

    def __init__(self, settings: TabPFNSettings) -> None:
        self.settings = settings

    def prepare(self) -> dict[str, str]:
        """Configure tabpfn offline and check weights and version (once)."""
        s = self.settings
        key = f"{s.weights_dir}|{s.package_version}"
        if key in _PREPARED:
            return _PREPARED[key]
        configure_tabpfn(
            s.weights_dir,
            allow_cpu_large_dataset=s.allow_cpu_large_dataset,
            max_batched_estimator_rows=s.max_batched_estimator_rows,
        )
        import tabpfn

        if str(tabpfn.__version__) != s.package_version:
            raise RuntimeError(
                f"tabpfn {tabpfn.__version__} is installed; {s.package_version} is "
                "pinned (ADR-0023)."
            )
        digests = verify_weights(s.weights_dir, [m.spec for m in s.models])
        _PREPARED[key] = digests
        return digests

    def build(self, model: TabPFNModel, *, fit_mode: str | None = None) -> Any:
        """A pinned classifier (``build_classifier``), cache options if asked."""
        s = self.settings
        cached = fit_mode == "fit_with_cache"
        return build_classifier(
            model.spec,
            s.weights_dir,
            seed=s.seed,
            n_estimators=model.n_estimators,
            feature_subsampling=model.feature_subsampling,
            ignore_pretraining_limits=model.ignore_pretraining_limits,
            device=s.device,
            inference_precision=s.inference_precision,
            fit_mode=fit_mode,
            kv_cache_precision=s.kv_cache_precision if cached else None,
            keep_cache_on_device=s.keep_cache_on_device if cached else None,
        )

    def check(self, clf: Any, n_columns: int) -> FitCheck:
        """Modality of t_k and the members that see it."""
        sizes, sees_time, _ = member_column_coverage(clf, n_columns)
        return FitCheck(
            time_modality=column_modality(clf, 0),
            n_members=len(sizes),
            members_seeing_time=sees_time,
        )

    @contextlib.contextmanager
    def context(self) -> Iterator[None]:
        """No network; on a GPU, deterministic mode warns instead of raising."""
        import torch

        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        if self.settings.device != "cpu":
            torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            with block_network():
                yield
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    def release(self) -> None:
        """Empty the MPS cache (nothing on the CPU)."""
        if self.settings.device == "mps":
            import torch

            torch.mps.empty_cache()

    def memory_gb(self) -> float | None:
        """MPS driver memory (GB); ``None`` on the CPU."""
        if self.settings.device != "mps":
            return None
        import torch

        return float(torch.mps.driver_allocated_memory()) / 2**30


# -----------------------------------------------------------------------------
# Fitted model.
# -----------------------------------------------------------------------------


def _frame_key(X: pd.DataFrame) -> str:
    """Identity of a feature matrix (values, shape and column names)."""
    values = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
    digest = hashlib.sha256(values.tobytes())
    digest.update(repr((values.shape, tuple(str(c) for c in X.columns))).encode())
    return digest.hexdigest()


def _fold_fingerprint(fold: FoldData) -> str:
    """Identity of a train fold: its RIDs and its proteome."""
    if fold.X is None:
        raise ValueError("tabpfn_interval: the fold carries no proteome.")
    digest = hashlib.sha256(np.asarray(fold.rids, dtype=np.int64).tobytes())
    digest.update(_frame_key(fold.X).encode())
    return digest.hexdigest()


@dataclass
class TabPFNIntervalFit:
    """A fitted configuration on one train fold.

    Attributes:
        config: The configuration.
        columns: Columns of the train matrix (a test fold must match them).
        positions: Positions of the features used, in the matrix's order.
        boundaries: t_k in days of the train fold.
        grid_times: Times predicted together for a test matrix (days): the
            boundaries, plus the extra survival horizons for an outer fit.
        preselection: Univariate Cox of the train fold.
        n_rows: Rows of the train interval table.
        n_positive: Of which with label 1.
        check: What the fitted classifier reports about t_k.
        fit_seconds: Wall time of the fit.
        clf: The classifier; ``None`` once released (a reused tuning fit keeps
            only its memoized probabilities).
        reused: Built from a tuning fit, not refitted.
        memo: Probabilities at ``grid_times`` per test matrix (key: its hash).
        predict_seconds: Wall time of every forward pass.
        clip_fractions: Monotone clip of every risk prediction.
    """

    config: TabPFNConfig
    columns: tuple[str, ...]
    positions: IntArray
    boundaries: FloatArray
    grid_times: tuple[float, ...]
    preselection: UnivariateCox
    n_rows: int
    n_positive: int
    check: FitCheck
    fit_seconds: float
    factory: ClassifierFactory
    clf: Any = None
    reused: bool = False
    memo: dict[str, FloatArray] = field(default_factory=dict)
    predict_seconds: list[float] = field(default_factory=list)
    clip_fractions: list[float] = field(default_factory=list)

    @property
    def features(self) -> tuple[str, ...]:
        """Names of the features used."""
        return tuple(self.columns[int(j)] for j in self.positions)

    def _features(self, X: pd.DataFrame) -> pd.DataFrame:
        if tuple(str(c) for c in X.columns) != self.columns:
            raise ValueError(
                "tabpfn_interval: the proteome columns differ from those of the "
                f"train fold ({X.shape[1]} against {len(self.columns)})."
            )
        return X.iloc[:, self.positions]

    def _forward(self, X: pd.DataFrame, times: Sequence[float]) -> FloatArray:
        if self.clf is None:
            raise RuntimeError(
                "tabpfn_interval: this fit has no classifier left (a reused tuning "
                "fit serves only the inner validation fold it predicted)."
            )
        with self.factory.context():
            start = time.perf_counter()
            probs = predict_at(self.clf, self._features(X), list(times))
            self.predict_seconds.append(time.perf_counter() - start)
        return np.asarray(probs, dtype=np.float64)

    def grid_probs(self, X: pd.DataFrame, *, memoize: bool = True) -> FloatArray:
        """p̂(x, t) at ``grid_times`` (one forward pass per new matrix)."""
        key = _frame_key(self._features(X))
        if key in self.memo:
            return self.memo[key]
        probs = self._forward(X, self.grid_times)
        if memoize:
            self.memo[key] = probs
        return probs

    def probs_at(self, X: pd.DataFrame, times: Sequence[float]) -> FloatArray:
        """p̂(x, t) at any times (unclipped); the grid's columns when it has them."""
        grid = np.asarray(self.grid_times, dtype=np.float64)
        matches = [np.flatnonzero(np.abs(grid - float(t)) <= _TIME_TOL) for t in times]
        if all(m.size for m in matches):
            probs = self.grid_probs(X)
            return probs[:, [int(m[0]) for m in matches]]
        return self._forward(X, times)

    def survival(
        self, X: pd.DataFrame, *, record: bool = False, memoize: bool = True
    ) -> tuple[FloatArray, float]:
        """Clipped Ŝ(t_k | x) at the boundaries, and the clip fraction."""
        probs = self.grid_probs(X, memoize=memoize)
        grid = np.asarray(self.grid_times, dtype=np.float64)
        columns = [
            int(np.flatnonzero(np.abs(grid - t) <= _TIME_TOL)[0])
            for t in self.boundaries
        ]
        surv, clip = survival_from_probs(probs[:, columns])
        if record:
            self.clip_fractions.append(float(clip))
        return surv, float(clip)

    def release(self) -> None:
        """Drop the classifier and free its device memory."""
        self.clf = None
        self.factory.release()

    def summary(self) -> pd.DataFrame:
        """One row with the fitted state of the fold (aggregates only)."""
        row: dict[str, Any] = {
            "config": self.config.name,
            "model": self.config.model,
            "features": self.config.option,
            "n_features": int(self.positions.size),
            "n_rows": self.n_rows,
            "n_positive": self.n_positive,
            "time_modality": self.check.time_modality,
            "n_members": self.check.n_members,
            "members_seeing_time": self.check.members_seeing_time,
            "fit_seconds": float(self.fit_seconds),
            "predict_seconds": float(sum(self.predict_seconds)),
            "n_forward_passes": len(self.predict_seconds),
            "test_clip_fraction": float(max(self.clip_fractions, default=0.0)),
            "reused": bool(self.reused),
            "preselection_not_converged": int((~self.preselection.converged).sum()),
        }
        for k, t in enumerate(self.boundaries, start=1):
            row[f"t{k}_days"] = float(t)
        return pd.DataFrame([row])


# -----------------------------------------------------------------------------
# The arm.
# -----------------------------------------------------------------------------


def _c_index(fold: FoldData, risk: FloatArray) -> float:
    from sksurv.exceptions import NoComparablePairException

    try:
        return concordance(fold.y, risk)
    except NoComparablePairException:
        return float("nan")


def _nan_to_none(values: Sequence[float]) -> list[float | None]:
    return [None if not np.isfinite(v) else float(v) for v in values]


class TabPFNIntervalArm:
    """TabPFN on the interval table (arm ``tabpfn_interval``).

    In each outer fold every configuration is fitted on each inner train fold
    (its own boundaries, preselection and rows) and scored by the C-index of
    r̂ on the inner validation fold; the configuration with the best mean (ties:
    the earlier one) is refitted on the outer train fold. With no scored
    configuration, the first one is used.

    Args:
        settings: The arm's settings.
        factory: Classifier factory; :class:`TabPFNFactory` by default.
        name: Store name of the arm.
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        settings: TabPFNSettings,
        *,
        factory: ClassifierFactory | None = None,
        name: str = "tabpfn_interval",
    ) -> None:
        self.settings = settings
        self.factory: ClassifierFactory = (
            TabPFNFactory(settings) if factory is None else factory
        )
        self.name: str = name
        self.config: dict[str, Any] = {
            "model": "tabpfn_interval",
            "selection": "mean_inner_c",
            "search": "grid",
            "intervals": N_INTERVALS,
            "formulation": "pooled",
            "time_column": TIME_COLUMN,
            "preselection": "univariate_cox_wald_breslow",
            "survival_off_boundaries": "model_at_t",
            "factory": self.factory.identity,
            **settings.as_config(),
        }
        # Inner-validation probabilities of the tuning fits of the outer fold
        # being tuned: {(fold_key, config): (train fingerprint, fit)}.
        self._tuned: dict[tuple[Any, str], tuple[str, TabPFNIntervalFit]] = {}

    # -- fitting -------------------------------------------------------------

    def _fit_on(
        self,
        train: FoldData,
        fold: IntervalFold,
        config: TabPFNConfig,
        grid_times: Sequence[float],
        *,
        fit_mode: str | None = None,
    ) -> TabPFNIntervalFit:
        """Fit one configuration on a train fold (its own table)."""
        if train.X is None:
            raise ValueError("tabpfn_interval: the fold carries no proteome.")
        assert train.time is not None and train.event is not None
        assert train.censor_time is not None
        k = option_size(config.option)
        if k is not None and k > train.X.shape[1]:
            raise ValueError(
                f"{config.name}: k = {k} exceeds the {train.X.shape[1]} proteins."
            )
        positions = fold.positions(config.option)
        table = build_interval_table(
            train.X.iloc[:, positions],
            train.time,
            train.event,
            train.censor_time,
            fold.boundaries,
        )
        model = self.settings.model(config.model)
        clf = self.factory.build(model, fit_mode=fit_mode)
        with self.factory.context():
            start = time.perf_counter()
            clf.fit(table.X, table.y)
            seconds = time.perf_counter() - start
        check = self.factory.check(clf, int(table.X.shape[1]))
        if check.time_modality != REQUIRED_TIME_MODALITY:
            raise TimeColumnNotNumericalError(
                f"{config.name}: t_k was typed {check.time_modality!r}, not "
                f"{REQUIRED_TIME_MODALITY!r} (plan B of ADR-0023 item 9 needs an ADR)."
            )
        grid = sorted(
            {float(t) for t in fold.boundaries} | {float(t) for t in grid_times}
        )
        return TabPFNIntervalFit(
            config=config,
            columns=tuple(str(c) for c in train.X.columns),
            positions=np.asarray(positions, dtype=np.int64),
            boundaries=np.asarray(fold.boundaries, dtype=np.float64),
            grid_times=tuple(grid),
            preselection=fold.preselection,
            n_rows=fold.n_rows,
            n_positive=int(fold.y.sum()),
            check=check,
            fit_seconds=seconds,
            factory=self.factory,
            clf=clf,
        )

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Score every configuration on the inner folds.

        Args:
            train: The outer train fold (unused).
            inner_folds: Its inner splits, each preprocessed on inner train.
            rng: The runner's fold generator (unused: a grid, and TabPFN uses
                the fixed seed of the settings).

        Returns:
            ``config`` (the choice), ``model``, ``features``, ``inner_c`` (its
            mean inner C); ``configs`` (per configuration: mean and per-fold
            inner C, fit and predict seconds, largest clip fraction, members
            seeing t_k); ``n_inner_failed`` (inner folds that could not form a
            table); ``max_clip_fraction``.
        """
        del train, rng
        self.factory.prepare()
        self._tuned.clear()
        s = self.settings
        record: dict[str, dict[str, Any]] = {
            c.name: {
                "fold_c": [],
                "fit_seconds": [],
                "predict_seconds": [],
                "clip": [],
                "members_seeing_time": [],
            }
            for c in s.configs
        }
        n_failed = 0
        for inner in inner_folds:
            try:
                fold = prepare_interval_fold(inner.train)
            except ValueError:
                fold = None
                n_failed += 1
            fingerprint = _fold_fingerprint(inner.train)
            for config in s.configs:
                entry = record[config.name]
                if fold is None or inner.val.X is None:
                    entry["fold_c"].append(float("nan"))
                    continue
                fit = self._fit_on(inner.train, fold, config, fold.boundaries.tolist())
                surv, clip = fit.survival(inner.val.X)
                entry["fold_c"].append(_c_index(inner.val, risk_from_survival(surv)))
                entry["fit_seconds"].append(fit.fit_seconds)
                entry["predict_seconds"].append(sum(fit.predict_seconds))
                entry["clip"].append(clip)
                entry["members_seeing_time"].append(fit.check.members_seeing_time)
                fit.release()
                if s.reuse_tuning_fits:
                    fit.reused = True
                    self._tuned[(inner.train.fold_key, config.name)] = (
                        fingerprint,
                        fit,
                    )
        means = [
            score_alpha(0.0, record[c.name]["fold_c"]).mean_cindex for c in s.configs
        ]
        finite = [m for m in means if np.isfinite(m)]
        best = means.index(max(finite)) if finite else 0
        chosen = s.configs[best]
        clips = [c for entry in record.values() for c in entry["clip"]]
        return {
            "config": chosen.name,
            "model": chosen.model,
            "features": chosen.option,
            "inner_c": None if not np.isfinite(means[best]) else float(means[best]),
            "configs": {
                c.name: {
                    "mean_c": None if not np.isfinite(m) else float(m),
                    "fold_c": _nan_to_none(record[c.name]["fold_c"]),
                    "fit_seconds": [float(v) for v in record[c.name]["fit_seconds"]],
                    "predict_seconds": [
                        float(v) for v in record[c.name]["predict_seconds"]
                    ],
                    "max_clip": float(max(record[c.name]["clip"], default=0.0)),
                    "members_seeing_time": [
                        int(v) for v in record[c.name]["members_seeing_time"]
                    ],
                }
                for c, m in zip(s.configs, means, strict=True)
            },
            "n_inner_failed": int(n_failed),
            "max_clip_fraction": float(max(clips, default=0.0)),
        }

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> TabPFNIntervalFit:
        """Fit the chosen configuration on ``train`` (``seed`` unused).

        An inner train fold whose tuning fit is kept (``reuse_tuning_fits``)
        is served from it, not refitted.
        """
        del seed
        config = self.settings.config(str(params["config"]))
        kept = self._tuned.get((train.fold_key, config.name))
        if kept is not None and kept[0] == _fold_fingerprint(train):
            return kept[1]
        self.factory.prepare()
        fold = prepare_interval_fold(train)
        extra = self.settings.extra_times if train.inner is None else ()
        return self._fit_on(train, fold, config, [*fold.boundaries.tolist(), *extra])

    def predict_risk(self, model: TabPFNIntervalFit, test: FoldData) -> FloatArray:
        """r̂ = mean over the boundaries of 1 − Ŝ(t_k | x)."""
        if test.X is None:
            raise ValueError("tabpfn_interval: the fold carries no proteome.")
        surv, _ = model.survival(test.X, record=True)
        return risk_from_survival(surv)

    def predict_survival(
        self, model: TabPFNIntervalFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """The clipped curve at the boundaries; 1 − p̂(x, t) elsewhere."""
        if test.X is None:
            raise ValueError("tabpfn_interval: the fold carries no proteome.")
        surv = 1.0 - model.probs_at(test.X, times)
        boundary_surv, _ = model.survival(test.X)
        for j, t in enumerate(times):
            close = np.flatnonzero(np.abs(model.boundaries - float(t)) <= _TIME_TOL)
            if close.size:
                surv[:, j] = boundary_surv[:, int(close[0])]
        return np.asarray(surv, dtype=np.float64)

    def artifacts(
        self, model: TabPFNIntervalFit, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """The fit summary and the fold's preselection (then frees the model)."""
        del train
        tables = {"fit": model.summary(), "preselection": model.preselection.table()}
        if not model.reused:
            model.release()
        return tables


# -----------------------------------------------------------------------------
# Permutation importance (repetition 1).
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ImportanceResult:
    """Permutation importance of one outer fold.

    Attributes:
        table: One row per protein of the fold's top ``n_proteins`` by |z|:
            ``protein``, ``rank``, ``z``, ``in_model``, ``c_perm``, ``drop``.
        c_base: Harrell's C of the unpermuted test fold.
        config: The configuration refitted.
        max_abs_diff_vs_store: Largest |r̂(cache) − r̂(stored)|, if given.
        fit_seconds: Wall time of the cached fit.
        predict_seconds: Wall time of every forward pass, summed.
        n_predicted: Proteins actually permuted and predicted.
        device_memory_gb: Device memory after the cached fit and the baseline
            prediction (MPS only), with the cache held.
    """

    table: pd.DataFrame
    c_base: float
    config: str
    max_abs_diff_vs_store: float | None
    fit_seconds: float
    predict_seconds: float
    n_predicted: int
    device_memory_gb: float | None


def permutation_importance(
    arm: TabPFNIntervalArm,
    train: FoldData,
    test: FoldData,
    params: Mapping[str, Any],
    *,
    n_proteins: int,
    seed: int,
    stored_risk: npt.ArrayLike | None = None,
) -> ImportanceResult:
    """Drop in Harrell's C when one protein is permuted among test patients.

    Refits the fold's chosen configuration on ``train`` with the settings'
    importance ``fit_mode`` (``fit_with_cache``), predicts the test fold, then
    permutes each of the ``n_proteins`` proteins with the largest |z| of the
    fold's preselection (one permutation of the test patients per protein,
    drawn from ``SeedSequence([seed, 603, rep, outer, rank])``) and records
    C(base) − C(permuted). A protein the configuration does not use has
    importance 0 by construction and is not predicted.

    Args:
        arm: The arm (its settings and factory).
        train: The outer train fold.
        test: The outer test fold, with its outcomes (evaluation only).
        params: The fold's stored params (the runner's fold table).
        n_proteins: Proteins evaluated (500 as preregistered).
        seed: Global seed.
        stored_risk: The arm's stored test risk of the fold (in the test
            fold's RID order), to check that the cached refit reproduces it.

    Returns:
        The :class:`ImportanceResult`.
    """
    if train.X is None or test.X is None:
        raise ValueError("permutation importance needs the proteome.")
    arm.factory.prepare()
    config = arm.settings.config(str(params["config"]))
    fold = prepare_interval_fold(train)
    fit = arm._fit_on(
        train,
        fold,
        config,
        fold.boundaries.tolist(),
        fit_mode=arm.settings.importance_fit_mode,
    )
    surv, _ = fit.survival(test.X, memoize=False)
    memory = arm.factory.memory_gb()
    base_risk = risk_from_survival(surv)
    c_base = _c_index(test, base_risk)
    diff: float | None = None
    if stored_risk is not None:
        stored = np.asarray(stored_risk, dtype=np.float64)
        if stored.shape != base_risk.shape:
            raise ValueError("stored_risk does not match the test fold.")
        diff = float(np.max(np.abs(stored - base_risk)))
    used = set(int(j) for j in fit.positions)
    ranking = fold.preselection.ranking()[: int(n_proteins)]
    rows: list[dict[str, Any]] = []
    for rank, column in enumerate(ranking, start=1):
        name = str(test.X.columns[int(column)])
        z = float(fold.preselection.z[int(column)])
        if int(column) not in used:
            rows.append(
                {
                    "protein": name,
                    "rank": rank,
                    "z": z,
                    "in_model": False,
                    "c_perm": c_base,
                    "drop": 0.0,
                }
            )
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(seed), IMPORTANCE_STREAM, int(test.rep), int(test.outer), rank]
            )
        )
        order = rng.permutation(test.n)
        permuted = test.X.copy()
        permuted.iloc[:, int(column)] = permuted.iloc[:, int(column)].to_numpy()[order]
        perm_surv, _ = fit.survival(permuted, memoize=False)
        c_perm = _c_index(test, risk_from_survival(perm_surv))
        rows.append(
            {
                "protein": name,
                "rank": rank,
                "z": z,
                "in_model": True,
                "c_perm": c_perm,
                "drop": c_base - c_perm,
            }
        )
    fit_seconds = fit.fit_seconds
    predict_seconds = float(sum(fit.predict_seconds))
    fit.release()
    return ImportanceResult(
        table=pd.DataFrame(rows),
        c_base=float(c_base),
        config=config.name,
        max_abs_diff_vs_store=diff,
        fit_seconds=float(fit_seconds),
        predict_seconds=predict_seconds,
        n_predicted=int(sum(1 for r in rows if r["in_model"])),
        device_memory_gb=memory,
    )
