"""Autoencoder and VAE arms with a Cox ridge head.

``pae_cox`` is the pathway autoencoder (:mod:`tfm.models.pathway_ae`) on one
mask (the expert mask ``expert_tau1``, a permuted control ``perm_sNNNN`` or a
co-expression mask ``coexp_vNN`` built on the fold's own training data) and
``vae_cox`` the VAE (:mod:`tfm.models.vae`); both feed their latents,
standardized on the training fold, to the shared Cox ridge head
(:func:`fit_cox_ridge`). Every fit goes through the training loop of
:mod:`tfm.training.representations` (:func:`train_representation`: early
stopping on ⌈15%⌉ of the training fold, fixed by the fold, never by the seed
or the mask).

**Tuning, per outer fold** (ADR-0021 item 6; ADR-0022 items 8–10):

1. Optuna TPE, ``n_trials`` trials (20), seeded from the runner's fold
   generator; each trial trains one model per inner fold (and per tuning
   mask) on the inner train fold with the tuning model seed, and its value is
   the mean inner-validation **reconstruction error** (no outcome). The
   expert mask tunes on itself; the permuted family on the mean over
   ``perm_s0001``–``perm_s0003`` (fixed in the arm's settings, used for all
   30 masks); the co-expression family on version 1 built inside each inner
   fold. A trial whose fit diverges returns NaN (Optuna marks it failed; it
   is never chosen).
2. The **Cox head's α**: the latents of the best trial's inner fits (no
   refit) enter the Cox ridge at every α of the grid, scored by the
   validation C-index; α is chosen by the mean inner C over the inner folds
   (and the tuning masks), with the clinical arms' rule
   (:func:`score_alpha`, :func:`best_alpha`).

**Final fits**: the runner calls :meth:`fit` once per model seed (5) on the
outer train fold, with the chosen hyperparameters and α, and stores the mean
risk of the seeds **within one mask** (never across masks).

Every fit's report (early stopping, divergence, the share of latent nodes
with near-zero variance, the check that the autoencoder's weights outside
the mask are exactly 0, the VAE's dead hidden units) is returned as the
``fit`` artifact; the head's coefficients are stored for the expert mask and
the VAE (aggregates only, no patient value).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import optuna
import pandas as pd
import torch
from scipy import sparse
from sksurv.exceptions import NoComparablePairException
from torch import nn

from tfm.data.coexpression import (
    ExpertLayout,
    fold_coexpression_mask,
    read_expert_layout,
)
from tfm.data.masks import sha256_file
from tfm.evaluation.metrics import concordance
from tfm.models.baselines import (
    COX_RIDGE_ALPHAS,
    COX_RIDGE_SOLVER,
    WARNING_KINDS,
    CoxRidgeFit,
    WarningLog,
    best_alpha,
    fit_cox_ridge,
    read_checked_file,
    read_mask_manifest,
    ridge_heads,
    score_alpha,
)
from tfm.models.pathway_ae import PathwayAutoencoder
from tfm.models.vae import VAE
from tfm.training.nested_cv import FoldData, InnerFold
from tfm.training.representations import (
    EarlyStoppingSettings,
    RepresentationFit,
    check_device,
    init_generator,
    train_representation,
)

FloatArray = npt.NDArray[np.float64]

#: The prediction seeds of a neural arm (5 per mask).
PREDICTION_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
#: Masks on which the permuted family is tuned (ADR-0021 item 6: the mean
#: objective over 3 masks, used for all 30).
PERMUTED_TUNING_MASKS: tuple[str, ...] = ("perm_s0001", "perm_s0002", "perm_s0003")
#: Co-expression version on which the co-expression family is tuned.
COEXP_TUNING_VERSION: int = 1
#: Variance below which a latent coordinate counts as collapsed or dead (the
#: "active units" cut-off of Burda et al. 2016, used for both models; the
#: share is logged for every fit).
NEAR_ZERO_VARIANCE: float = 0.01
#: Random trials before TPE models the objective (Optuna's default).
N_STARTUP_TRIALS: int = 10

_PERM_RE = re.compile(r"^perm_s\d{4}$")
_COEXP_RE = re.compile(r"^coexp_v(\d{2})$")


# -----------------------------------------------------------------------------
# Settings and search spaces.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RepresentationArmSettings:
    """Settings shared by ``pae_cox`` and ``vae_cox``.

    Attributes:
        alphas: Ridge strengths of the Cox head (grid order; ties go first).
        n_trials: Optuna trials per outer fold (20, the same for every arm).
        n_startup_trials: Random trials before TPE.
        tuning_seed: Model seed of every tuning fit (one seed, the same for
            every mask and fold: the search compares hyperparameters, not
            initializations).
        base_seed: The global seed (``cfg.seed``): the early-stopping splits.
        device: ``cpu`` or ``mps`` (one device per arm).
        near_zero_variance: Threshold of the collapsed-latent share.
        optuna_dir: Folder for the studies (one SQLite file each), or
            ``None`` to keep them in memory.
    """

    alphas: tuple[float, ...] = COX_RIDGE_ALPHAS
    n_trials: int = 20
    n_startup_trials: int = N_STARTUP_TRIALS
    tuning_seed: int = PREDICTION_SEEDS[0]
    base_seed: int = 42
    device: str = "cpu"
    near_zero_variance: float = NEAR_ZERO_VARIANCE
    optuna_dir: str | None = None

    def __post_init__(self) -> None:
        alphas = tuple(float(a) for a in self.alphas)
        object.__setattr__(self, "alphas", alphas)
        if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
            raise ValueError("Ridge strengths must be positive and finite.")
        if len(set(alphas)) != len(alphas):
            raise ValueError("The alpha grid repeats a value.")
        if int(self.n_trials) < 1 or int(self.n_startup_trials) < 0:
            raise ValueError("n_trials must be >= 1 and n_startup_trials >= 0.")
        if int(self.tuning_seed) < 0:
            raise ValueError("tuning_seed must be non-negative.")
        if not (self.near_zero_variance >= 0.0):
            raise ValueError("near_zero_variance must be non-negative.")
        check_device(self.device)

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (part of the arm's identity in the store)."""
        return {
            "alphas": list(self.alphas),
            "n_trials": int(self.n_trials),
            "n_startup_trials": int(self.n_startup_trials),
            "tuning_seed": int(self.tuning_seed),
            "base_seed": int(self.base_seed),
            "device": str(self.device),
            "near_zero_variance": float(self.near_zero_variance),
        }


def suggest(
    trial: optuna.Trial, space: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Draw one point of a search space written as in ``configs/model/*.yaml``.

    Types: ``loguniform`` and ``uniform`` (``low``, ``high``) and
    ``categorical`` (``choices``). Parameters are drawn in the order of the
    mapping, so a seeded sampler gives the same sequence on every run.

    Raises:
        ValueError: On an unknown type.
    """
    point: dict[str, Any] = {}
    for name, spec in space.items():
        kind = str(spec["type"])
        if kind == "loguniform":
            point[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=True
            )
        elif kind == "uniform":
            point[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"])
            )
        elif kind == "categorical":
            point[name] = trial.suggest_categorical(name, list(spec["choices"]))
        else:
            raise ValueError(f"Unknown search-space type {kind!r} for {name!r}.")
    return point


def defaults_of(
    model_cfg: Mapping[str, Any], space: Mapping[str, Any]
) -> dict[str, Any]:
    """The config's own values of the searched hyperparameters (the fallback
    when every trial of a study fails)."""
    return {name: model_cfg[name] for name in space}


# -----------------------------------------------------------------------------
# One fit.
# -----------------------------------------------------------------------------


@dataclass
class _Fitted:
    """A trained representation model and its training report."""

    model: nn.Module
    report: RepresentationFit
    extra: dict[str, Any]


def _train(
    build: Callable[[torch.Generator], nn.Module],
    fold: FoldData,
    seed: int,
    settings: RepresentationArmSettings,
    early: EarlyStoppingSettings,
    where: str,
) -> _Fitted:
    """Build a model on the CPU from ``seed``, move it to the arm's device and
    train it on ``fold`` with early stopping."""
    if fold.X is None or fold.event is None:
        raise RuntimeError(f"{where}: the training fold has no proteome or outcomes.")
    model = build(init_generator(int(seed)))
    model.to(check_device(settings.device))
    report = train_representation(
        model,
        fold.X,
        fold.event,
        fold_key=fold.fold_key,
        seed=int(seed),
        base_seed=int(settings.base_seed),
        settings=early,
    )
    return _Fitted(model=model, report=report, extra={})


def _latents(model: nn.Module, X: pd.DataFrame) -> FloatArray:
    values = cast(Any, model).latents(X)
    return np.asarray(values, dtype=np.float64)


def _report_row(fitted: _Fitted, near_zero: float, prefix: str = "") -> dict[str, Any]:
    report = fitted.report
    variance = np.asarray(report.latent_variance, dtype=np.float64)
    return {
        f"{prefix}best_epoch": int(report.best_epoch),
        f"{prefix}best_val_error": float(report.best_val_error),
        f"{prefix}n_epochs": int(report.n_epochs),
        f"{prefix}stopped_early": bool(report.stopped_early),
        f"{prefix}diverged": bool(report.diverged),
        f"{prefix}seconds": float(report.seconds),
        f"{prefix}threads": int(report.threads),
        f"{prefix}device": str(report.device),
        f"{prefix}n_latent": int(variance.size),
        f"{prefix}near_zero_share": (
            float(np.mean(variance < near_zero)) if variance.size else float("nan")
        ),
        **{f"{prefix}{k}": v for k, v in fitted.extra.items()},
    }


# -----------------------------------------------------------------------------
# Tuning.
# -----------------------------------------------------------------------------


@dataclass
class _TuningFit:
    """What the α step needs from one inner fit of a trial."""

    train_latents: FloatArray
    train_event: npt.NDArray[np.bool_]
    train_time: FloatArray
    val_latents: FloatArray
    val_y: Any
    val_error: float
    diverged: bool
    near_zero_share: float


def _study(
    settings: RepresentationArmSettings, sampler_seed: int, name: str
) -> optuna.Study:
    sampler = optuna.samplers.TPESampler(
        seed=int(sampler_seed), n_startup_trials=int(settings.n_startup_trials)
    )
    storage: str | None = None
    if settings.optuna_dir is not None:
        folder = Path(settings.optuna_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.db"
        if path.exists():  # a rerun starts a fresh study (the runner resumes
            path.unlink()  # finished tunings from its own checkpoints)
        storage = f"sqlite:///{path.as_posix()}"
    return optuna.create_study(
        direction="minimize", sampler=sampler, storage=storage, study_name=name
    )


def tune_representation(
    *,
    space: Mapping[str, Mapping[str, Any]],
    defaults: Mapping[str, Any],
    run_trial: Callable[[Mapping[str, Any]], list[_TuningFit]],
    settings: RepresentationArmSettings,
    sampler_seed: int,
    study_name: str,
) -> dict[str, Any]:
    """Optuna search on the reconstruction error, then the head's α.

    Args:
        space: The search space (``configs/model/*.yaml``).
        defaults: The config's values, used only if every trial fails.
        run_trial: Trains the tuning models of one hyperparameter point and
            returns one :class:`_TuningFit` per inner fold (and tuning mask).
        settings: The arm's settings.
        sampler_seed: Seed of the TPE sampler (from the runner's generator).
        study_name: Name of the study (and of its SQLite file).

    Returns:
        JSON-serializable params: ``hp`` (the chosen point), ``alpha``,
        ``alpha_index``, ``inner_c`` (mean inner C of every α), and an audit
        of the search (``best_trial``, ``best_value``, ``trial_values``,
        ``n_failed_trials``, ``fallback``, ``near_zero_share``, ``warnings``).
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = _study(settings, sampler_seed, study_name)
    best: dict[str, Any] = {"value": math.inf, "fits": None, "trial": -1}

    def objective(trial: optuna.Trial) -> float:
        point = suggest(trial, space)
        fits = run_trial(point)
        errors = [f.val_error for f in fits]
        value = (
            float(np.mean(errors))
            if fits and not any(f.diverged for f in fits) and np.isfinite(errors).all()
            else float("nan")
        )
        if np.isfinite(value) and value < best["value"]:
            best.update(value=value, fits=fits, trial=trial.number, hp=dict(point))
        return value

    study.optimize(objective, n_trials=int(settings.n_trials))
    values = [
        None if t.value is None or not np.isfinite(t.value) else float(t.value)
        for t in study.trials
    ]
    fallback = best["fits"] is None
    if fallback:
        hp = dict(defaults)
        fits = run_trial(hp)
    else:
        hp = dict(best["hp"])
        fits = best["fits"]
    alphas = settings.alphas
    grid = np.full((len(fits), len(alphas)), np.nan)
    log = WarningLog()
    newton_max = 0
    for j, fit in enumerate(fits):
        heads = ridge_heads(fit.train_latents, fit.train_event, fit.train_time, alphas)
        for a, head in enumerate(heads):
            if head is None:
                continue
            log.merge(head.warnings)
            newton_max = max(newton_max, head.n_iter)
            try:
                grid[j, a] = concordance(
                    fit.val_y, head.linear_predictor(fit.val_latents)
                )
            except (NoComparablePairException, ValueError):
                continue
    scores = [score_alpha(alphas[a], grid[:, a].tolist()) for a in range(len(alphas))]
    chosen = best_alpha(scores)
    index = alphas.index(chosen)
    return {
        "hp": {k: _json_value(v) for k, v in hp.items()},
        "alpha": float(chosen),
        "alpha_index": int(index),
        "inner_c": [
            None if np.isnan(s.mean_cindex) else float(s.mean_cindex) for s in scores
        ],
        "n_inner_scored": int(np.isfinite(grid[:, index]).sum()),
        "n_inner_failed": int(np.isnan(grid).sum()),
        "best_trial": int(best["trial"]),
        "best_value": None if fallback else float(best["value"]),
        "trial_values": values,
        "n_failed_trials": int(sum(v is None for v in values)),
        "fallback": bool(fallback),
        "n_tuning_fits": int(len(fits)),
        "near_zero_share": float(np.mean([f.near_zero_share for f in fits])),
        "newton_iter_max": int(newton_max),
        "warnings": log.as_dict(),
    }


def _json_value(value: Any) -> Any:
    """A hyperparameter as a plain JSON value (int, float, bool or str)."""
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value)


def _tuning_fit(fitted: _Fitted, fold: InnerFold, near_zero: float) -> _TuningFit:
    train, val = fold.train, fold.val
    assert train.X is not None and val.X is not None
    assert train.event is not None and train.time is not None
    variance = np.asarray(fitted.report.latent_variance, dtype=np.float64)
    return _TuningFit(
        train_latents=_latents(fitted.model, train.X),
        train_event=np.asarray(train.event, dtype=bool),
        train_time=np.asarray(train.time, dtype=np.float64),
        val_latents=_latents(fitted.model, val.X),
        val_y=val.y,
        val_error=float(cast(Any, fitted.model).reconstruction_error(val.X)),
        diverged=bool(fitted.report.diverged),
        near_zero_share=float(np.mean(variance < near_zero)) if variance.size else 0.0,
    )


def _sampler_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


# -----------------------------------------------------------------------------
# The fitted model of a final fit.
# -----------------------------------------------------------------------------


@dataclass
class RepresentationCoxFit:
    """A trained representation model and its Cox head (one fold, mask, seed).

    Attributes:
        model: The trained autoencoder or VAE (evaluation mode).
        head: The Cox ridge on its train-standardized latents.
        report: The model's training report.
        hp: The hyperparameters it was trained with.
        alpha_index: Position of α in the ridge grid.
        extra: Model-specific checks (weights outside the mask, dead units,
            mask coverage).
    """

    model: nn.Module
    head: CoxRidgeFit
    report: RepresentationFit
    hp: dict[str, Any]
    alpha_index: int
    extra: dict[str, Any]

    def latents(self, X: pd.DataFrame) -> FloatArray:
        """The model's latents of ``X`` (float64)."""
        return _latents(self.model, X)

    def summary(self, near_zero: float) -> pd.DataFrame:
        """One row with the fit's state (aggregates only)."""
        fitted = _Fitted(self.model, self.report, self.extra)
        return pd.DataFrame(
            [
                {
                    **{f"hp_{k}": v for k, v in self.hp.items()},
                    "alpha": self.head.alpha,
                    "alpha_index": self.alpha_index,
                    **_report_row(fitted, near_zero),
                    "newton_iter": self.head.n_iter,
                    "train_lp_sd": self.head.train_lp_sd,
                    "train_lp_max_abs": self.head.train_lp_max_abs,
                    **{
                        f"warn_{kind}": self.head.warnings.counts[kind]
                        for kind in WARNING_KINDS
                    },
                }
            ]
        )

    def coefficients(self, n_nodes: int | None = None) -> pd.DataFrame:
        """One row per latent: ``kind`` (node, dense or latent), ``index``,
        ``coef`` (per train sd) and ``score_sd``."""
        p = int(self.head.coef.shape[0])
        if n_nodes is None:
            kinds = ["latent"] * p
            index = np.arange(p)
        else:
            kinds = ["node"] * n_nodes + ["dense"] * (p - n_nodes)
            index = np.concatenate([np.arange(n_nodes), np.arange(1, p - n_nodes + 1)])
        return pd.DataFrame(
            {
                "kind": kinds,
                "index": index.astype(np.int64),
                "coef": self.head.coef,
                "score_sd": self.head.scale,
            }
        )


def _final_fit(
    fitted: _Fitted,
    train: FoldData,
    params: Mapping[str, Any],
    alphas: Sequence[float],
) -> RepresentationCoxFit:
    index = int(params["alpha_index"])
    if not 0 <= index < len(alphas) or float(alphas[index]) != float(params["alpha"]):
        raise ValueError("The chosen alpha is not at alpha_index of the grid.")
    assert train.X is not None and train.event is not None and train.time is not None
    latents = _latents(fitted.model, train.X)
    head = fit_cox_ridge(latents, train.event, train.time, float(alphas[index]))
    return RepresentationCoxFit(
        model=fitted.model,
        head=head,
        report=fitted.report,
        hp=dict(params["hp"]),
        alpha_index=index,
        extra=dict(fitted.extra),
    )


def _fold_frame(fold: FoldData, where: str) -> pd.DataFrame:
    if fold.X is None:
        raise ValueError(f"{where}: the fold carries no proteome.")
    return fold.X


# -----------------------------------------------------------------------------
# pae_cox.
# -----------------------------------------------------------------------------


def mask_family(mask_id: str, expert: str) -> str:
    """``expert``, ``perm`` or ``coexp`` (the tuning group of a mask).

    Raises:
        ValueError: On a name of none of the three families.
    """
    if mask_id == expert:
        return "expert"
    if _PERM_RE.match(mask_id):
        return "perm"
    if _COEXP_RE.match(mask_id):
        return "coexp"
    raise ValueError(
        f"{mask_id!r} is not the expert mask, a perm_sNNNN or a coexp_vNN mask."
    )


@dataclass(frozen=True)
class PaeMaskSettings:
    """Where ``pae_cox`` reads its masks.

    Attributes:
        masks_dir: ``data/processed/masks`` (sha256-checked).
        expert: The expert mask.
        permuted_tuning: Masks on which the permuted family is tuned.
        coexp_dir: The co-expression cache, or ``None`` if the
            run has no co-expression mask.
        coexp_tuning_version: Version on which that family is tuned.
        coexp_on_miss: ``raise`` (default: never rebuild a module on another
            machine) or ``build``.
    """

    masks_dir: str
    expert: str = "expert_tau1"
    permuted_tuning: tuple[str, ...] = PERMUTED_TUNING_MASKS
    coexp_dir: str | None = None
    coexp_tuning_version: int = COEXP_TUNING_VERSION
    coexp_on_miss: str = "raise"

    def __post_init__(self) -> None:
        object.__setattr__(self, "permuted_tuning", tuple(self.permuted_tuning))
        if not self.permuted_tuning or any(
            not _PERM_RE.match(m) for m in self.permuted_tuning
        ):
            raise ValueError("permuted_tuning must name perm_sNNNN masks.")
        if self.coexp_on_miss not in ("raise", "build"):
            raise ValueError("coexp_on_miss must be 'raise' or 'build'.")
        if int(self.coexp_tuning_version) < 1:
            raise ValueError("coexp_tuning_version must be >= 1.")

    def as_config(self) -> dict[str, Any]:
        """JSON-serializable form (no paths: they differ between machines)."""
        return {
            "expert": self.expert,
            "permuted_tuning": list(self.permuted_tuning),
            "coexp": self.coexp_dir is not None,
            "coexp_tuning_version": int(self.coexp_tuning_version),
            "coexp_on_miss": self.coexp_on_miss,
        }


class PathwayAeCox:
    """``pae_cox`` bound to one mask (see the module docstring).

    Args:
        parent: The arm (:class:`PathwayAeCoxArm`).
        mask_id: The mask's name.
    """

    uses_proteomics: bool = True

    def __init__(self, parent: PathwayAeCoxArm, mask_id: str) -> None:
        self.parent = parent
        self.mask_id = str(mask_id)
        self.family = mask_family(self.mask_id, parent.masks.expert)
        self.name = parent.name
        self.config = parent.config
        match = _COEXP_RE.match(self.mask_id)
        self.version: int | None = int(match.group(1)) if match else None

    # -- masks ---------------------------------------------------------------

    def _mask(self, mask_id: str, fold: FoldData) -> sparse.csr_matrix:
        """The mask ``mask_id`` for a model trained on ``fold``."""
        match = _COEXP_RE.match(mask_id)
        if match is None:
            return self.parent.static_mask(mask_id)
        return self.parent.coexp_mask(fold, int(match.group(1)))

    def _tuning_masks(self) -> list[str]:
        masks = self.parent.masks
        if self.family == "expert":
            return [masks.expert]
        if self.family == "perm":
            return list(masks.permuted_tuning)
        return [f"coexp_v{int(masks.coexp_tuning_version):02d}"]

    def _build(
        self, mask: sparse.csr_matrix, hp: Mapping[str, Any]
    ) -> Callable[[torch.Generator], nn.Module]:
        cfg = self.parent.model_cfg
        unassigned = self.parent.unassigned

        def build(generator: torch.Generator) -> nn.Module:
            return PathwayAutoencoder.from_config(
                cfg,
                mask,
                unassigned,
                d_u=int(hp["d_u"]),
                l1_lambda=float(hp["l1_lambda"]),
                l2_lambda=float(hp["l2_lambda"]),
                generator=generator,
            )

        return build

    def _early(self, hp: Mapping[str, Any]) -> EarlyStoppingSettings:
        return EarlyStoppingSettings.from_config(
            self.parent.model_cfg, lr=float(hp["lr"]), batch_size=int(hp["batch_size"])
        )

    def _fit_model(
        self, mask_id: str, fold: FoldData, hp: Mapping[str, Any], seed: int, where: str
    ) -> _Fitted:
        mask = self._mask(mask_id, fold)
        fitted = _train(
            self._build(mask, hp),
            fold,
            seed,
            self.parent.settings,
            self._early(hp),
            where,
        )
        model = cast(Any, fitted.model)
        fitted.extra = {
            "max_abs_outside_mask": float(model.max_abs_outside_mask()),
            "n_assigned": int(model.n_assigned),
            "n_dropped": int(model.n_dropped),
        }
        return fitted

    # -- the Arm protocol ----------------------------------------------------

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Optuna on the inner reconstruction error of the family's tuning
        masks, then α by the mean inner C of the best trial's latents."""
        _fold_frame(train, "pae_cox tune")
        settings = self.parent.settings
        masks = self._tuning_masks()
        rep, outer = train.fold_key[0], train.fold_key[1]

        def run_trial(hp: Mapping[str, Any]) -> list[_TuningFit]:
            fits: list[_TuningFit] = []
            for fold in inner_folds:
                for mask_id in masks:
                    fitted = self._fit_model(
                        mask_id, fold.train, hp, settings.tuning_seed, "pae_cox tune"
                    )
                    fits.append(_tuning_fit(fitted, fold, settings.near_zero_variance))
                    if fits[-1].diverged:
                        return fits
            return fits

        params = tune_representation(
            space=self.parent.space,
            defaults=defaults_of(self.parent.model_cfg, self.parent.space),
            run_trial=run_trial,
            settings=settings,
            sampler_seed=_sampler_seed(rng),
            study_name=f"{self.name}_rep{rep}_outer{outer}_{self.family}",
        )
        params["family"] = self.family
        params["tuning_masks"] = masks
        return params

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> RepresentationCoxFit:
        """Train the autoencoder on ``train`` with the chosen hyperparameters
        and this model seed, then the Cox head at the chosen α."""
        if seed < 0:
            raise ValueError("pae_cox needs model seeds (run_nested_cv(seeds=...)).")
        fitted = self._fit_model(self.mask_id, train, params["hp"], seed, "pae_cox fit")
        return _final_fit(fitted, train, params, self.parent.settings.alphas)

    def predict_risk(self, model: RepresentationCoxFit, test: FoldData) -> FloatArray:
        """Linear predictor of the Cox head on the test latents."""
        latents = model.latents(_fold_frame(test, "pae_cox predict"))
        return model.head.linear_predictor(latents)

    def predict_survival(
        self, model: RepresentationCoxFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x) with Breslow's baseline of the train fold."""
        latents = model.latents(_fold_frame(test, "pae_cox predict"))
        return model.head.survival(latents, times)

    def artifacts(
        self, model: RepresentationCoxFit, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """``fit`` for every mask and seed; ``coef`` for the expert mask."""
        del train
        tables = {"fit": model.summary(self.parent.settings.near_zero_variance)}
        if self.family == "expert":
            k = int(cast(Any, model.model).n_latent) - int(model.hp["d_u"])
            tables["coef"] = model.coefficients(n_nodes=k)
        return tables


class PathwayAeCoxArm:
    """The ``pae_cox`` arm: :class:`PathwayAeCox` for any mask of the run.

    The runner binds it to each mask (:meth:`for_mask`); masks of one family
    share a tuning group (:meth:`tuning_group`: ``expert``, ``perm`` or
    ``coexp``), so the permuted and co-expression families are tuned once
    per outer fold on their tuning masks.

    Args:
        model_cfg: The ``model`` node (``configs/model/pathway_ae.yaml``).
        masks: Where the masks are.
        settings: The arm's settings.
        name: Store name.
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        model_cfg: Mapping[str, Any],
        masks: PaeMaskSettings,
        settings: RepresentationArmSettings | None = None,
        *,
        name: str = "pae_cox",
    ) -> None:
        self.model_cfg: dict[str, Any] = _plain(model_cfg)
        self.space: dict[str, Any] = _plain(self.model_cfg.pop("search_space"))
        self.masks = masks
        self.settings = RepresentationArmSettings() if settings is None else settings
        self.name = name
        masks_dir = Path(masks.masks_dir)
        self._manifest = read_mask_manifest(masks_dir)
        unassigned = read_checked_file(masks_dir, "unassigned_rows.npy", self._manifest)
        self.unassigned = np.sort(np.load(unassigned).astype(np.int64))
        self.layout: ExpertLayout | None = (
            read_expert_layout(masks_dir, masks.expert) if masks.coexp_dir else None
        )
        self._static: dict[str, sparse.csr_matrix] = {}
        self.config: dict[str, Any] = {
            "model": "pathway_ae_cox_ridge",
            "selection": "optuna_tpe_reconstruction_then_alpha_by_inner_c",
            "pathway_ae": {k: v for k, v in self.model_cfg.items() if k != "name"},
            "search_space": self.space,
            "masks": masks.as_config(),
            "masks_manifest_sha256": sha256_file(masks_dir / "manifest.csv"),
            "cox_solver": COX_RIDGE_SOLVER,
            "torch_version": str(torch.__version__),
            "optuna_version": str(optuna.__version__),
            "numpy_version": str(np.__version__),
            **self.settings.as_config(),
        }

    def static_mask(self, mask_id: str) -> sparse.csr_matrix:
        """An expert or permuted mask from its sha256-checked file (cached)."""
        cached = self._static.get(mask_id)
        if cached is None:
            path = read_checked_file(
                Path(self.masks.masks_dir), f"{mask_id}.npz", self._manifest
            )
            cached = sparse.load_npz(path).tocsr().astype(bool)
            degrees = np.asarray(cached.sum(axis=1)).ravel()
            if np.any(degrees[self.unassigned] > 0):
                raise ValueError(f"{mask_id}: a dense-block protein has a node.")
            self._static[mask_id] = cached
        return cached

    def coexp_mask(self, fold: FoldData, version: int) -> sparse.csr_matrix:
        """The co-expression mask of ``version`` built on ``fold``'s train
        matrix (read from the co-expression cache)."""
        if self.layout is None or self.masks.coexp_dir is None:
            raise RuntimeError("pae_cox: no co-expression cache was configured.")
        rep, outer, inner = fold.fold_key
        return fold_coexpression_mask(
            _fold_frame(fold, "pae_cox coexp"),
            self.layout,
            rep=int(rep),
            outer=int(outer),
            inner=None if inner is None else int(inner),
            version=int(version),
            base_seed=int(self.settings.base_seed),
            cache_dir=self.masks.coexp_dir,
            on_miss="raise" if self.masks.coexp_on_miss == "raise" else "build",
        )

    def for_mask(self, mask_id: str) -> PathwayAeCox:
        """The arm bound to one mask."""
        return PathwayAeCox(self, mask_id)

    def tuning_group(self, mask_id: str) -> str:
        """``expert``, ``perm`` or ``coexp``."""
        return mask_family(mask_id, self.masks.expert)

    def _unbound(self) -> RuntimeError:
        return RuntimeError("pae_cox needs a mask: the runner binds it with for_mask.")

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Not callable: bind a mask first."""
        raise self._unbound()

    def fit(self, train: FoldData, params: Mapping[str, Any], seed: int) -> Any:
        """Not callable: bind a mask first."""
        raise self._unbound()

    def predict_risk(self, model: Any, test: FoldData) -> FloatArray:
        """Not callable: bind a mask first."""
        raise self._unbound()


# -----------------------------------------------------------------------------
# vae_cox.
# -----------------------------------------------------------------------------


class VaeCoxArm:
    """The ``vae_cox`` arm: the VAE and the Cox head on μ.

    Args:
        model_cfg: The VAE's ``model`` node (``configs/model/vae.yaml``).
        settings: The arm's settings.
        name: Store name.
    """

    uses_proteomics: bool = True

    def __init__(
        self,
        model_cfg: Mapping[str, Any],
        settings: RepresentationArmSettings | None = None,
        *,
        name: str = "vae_cox",
    ) -> None:
        self.model_cfg: dict[str, Any] = _plain(model_cfg)
        self.space: dict[str, Any] = _plain(self.model_cfg.pop("search_space"))
        self.settings = RepresentationArmSettings() if settings is None else settings
        self.name = name
        self.config: dict[str, Any] = {
            "model": "vae_cox_ridge",
            "selection": "optuna_tpe_reconstruction_then_alpha_by_inner_c",
            "vae": {k: v for k, v in self.model_cfg.items() if k != "name"},
            "search_space": self.space,
            "cox_solver": COX_RIDGE_SOLVER,
            "torch_version": str(torch.__version__),
            "optuna_version": str(optuna.__version__),
            "numpy_version": str(np.__version__),
            **self.settings.as_config(),
        }

    def _hp(self, hp: Mapping[str, Any]) -> dict[str, Any]:
        """The searched values plus the fixed batch size (64)."""
        full = dict(hp)
        full.setdefault("batch_size", int(self.model_cfg["batch_size"]))
        return full

    def _fit_model(
        self, fold: FoldData, hp: Mapping[str, Any], seed: int, where: str
    ) -> _Fitted:
        X = _fold_frame(fold, where)
        full = self._hp(hp)
        cfg = self.model_cfg

        def build(generator: torch.Generator) -> nn.Module:
            return VAE.from_config(
                cfg,
                int(X.shape[1]),
                latent_dim=int(full["latent_dim"]),
                beta=float(full["beta"]),
                dropout=float(full["dropout"]),
                weight_decay=float(full["weight_decay"]),
                generator=generator,
            )

        early = EarlyStoppingSettings.from_config(
            cfg, lr=float(full["lr"]), batch_size=int(full["batch_size"])
        )
        fitted = _train(build, fold, seed, self.settings, early, where)
        diagnostics = cast(Any, fitted.model).diagnostics(X)
        fitted.extra = {
            "dead_hidden_encoder": float(diagnostics.dead_hidden_encoder),
            "dead_hidden_decoder": float(diagnostics.dead_hidden_decoder),
        }
        return fitted

    def tune(
        self,
        train: FoldData,
        inner_folds: Sequence[InnerFold],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Optuna on the inner reconstruction error from μ, then α."""
        _fold_frame(train, "vae_cox tune")
        settings = self.settings
        rep, outer = train.fold_key[0], train.fold_key[1]

        def run_trial(hp: Mapping[str, Any]) -> list[_TuningFit]:
            fits: list[_TuningFit] = []
            for fold in inner_folds:
                fitted = self._fit_model(
                    fold.train, hp, settings.tuning_seed, "vae_cox tune"
                )
                fits.append(_tuning_fit(fitted, fold, settings.near_zero_variance))
                if fits[-1].diverged:
                    return fits
            return fits

        params = tune_representation(
            space=self.space,
            defaults=defaults_of(self.model_cfg, self.space),
            run_trial=run_trial,
            settings=settings,
            sampler_seed=_sampler_seed(rng),
            study_name=f"{self.name}_rep{rep}_outer{outer}",
        )
        params["hp"] = self._hp(params["hp"])
        return params

    def fit(
        self, train: FoldData, params: Mapping[str, Any], seed: int
    ) -> RepresentationCoxFit:
        """Train the VAE with this seed, then the Cox head on μ."""
        if seed < 0:
            raise ValueError("vae_cox needs model seeds (run_nested_cv(seeds=...)).")
        fitted = self._fit_model(train, params["hp"], seed, "vae_cox fit")
        return _final_fit(fitted, train, params, self.settings.alphas)

    def predict_risk(self, model: RepresentationCoxFit, test: FoldData) -> FloatArray:
        """Linear predictor of the Cox head on μ of the test fold."""
        return model.head.linear_predictor(model.latents(_fold_frame(test, "vae_cox")))

    def predict_survival(
        self, model: RepresentationCoxFit, test: FoldData, times: Sequence[float]
    ) -> FloatArray:
        """Ŝ(t | x) with Breslow's baseline of the train fold."""
        return model.head.survival(model.latents(_fold_frame(test, "vae_cox")), times)

    def artifacts(
        self, model: RepresentationCoxFit, train: FoldData
    ) -> dict[str, pd.DataFrame]:
        """``fit`` and ``coef`` (one row per latent dimension)."""
        del train
        return {
            "fit": model.summary(self.settings.near_zero_variance),
            "coef": model.coefficients(),
        }


def _plain(node: Mapping[str, Any]) -> dict[str, Any]:
    """A config node as plain JSON-serializable Python (OmegaConf or dict)."""
    out: dict[str, Any] = {}
    for key, value in node.items():
        if isinstance(value, Mapping):
            out[str(key)] = _plain(value)
        elif isinstance(value, (list, tuple)) or (
            hasattr(value, "__iter__") and not isinstance(value, (str, bytes))
        ):
            out[str(key)] = [_plain(v) if isinstance(v, Mapping) else v for v in value]
        else:
            out[str(key)] = value
    return out
