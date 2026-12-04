"""Training loops of the representation models.

Two loops, shared by the pathway autoencoder (:mod:`tfm.models.pathway_ae`)
and the VAE (:mod:`tfm.models.vae`), so that every representation of the
project is trained the same way (equal treatment of the arms; ADR-0022
item 8):

* :func:`train_representation`, for prediction: Adam, batches of
  32 or 64, at most 200 epochs and early stopping with patience 20 on a share
  of the training rows (15%) stratified by event. That split comes from the
  fold (:func:`early_stopping_split`), never from the model seed, so it is
  the same for every seed and every mask of a fold. The model is fitted on
  the other 85% and ends with the weights of its best validation epoch. The
  test fold never enters: the loop receives the training rows only.
* :func:`train_to_convergence`, for the stability analysis: the
  whole training fold, stopping when the training objective changes by less
  than ``tol`` (relative) over ``window`` epochs (1e-5 over 50 epochs, at
  most 2,000).

**What a model must offer** (:class:`RepresentationModel`): ``loss(x)`` with
``total`` and ``reconstruction``, ``reconstruction_error(x)`` (the
early-stopping criterion: mean squared error without penalties, in evaluation
mode) and ``latents(x)``. A model with a KL warm-up (the VAE,
:class:`SupportsEpoch`) is told the epoch with ``set_epoch`` at the start of
every epoch, and ``set_epoch(None)`` at the end.

**Seeds** (:func:`seed_streams`). The model seed ``s`` gives three
independent streams: the initialization (:func:`init_generator`, used by the
caller to build the model), the batch order (a dedicated generator, one
permutation per epoch) and the training noise of the VAE (its ``eps`` and its
dropout masks, drawn from the global torch generator). The loops fork the
global CPU generator, seed it from the noise stream and restore it on exit,
so a fit depends on its inputs only, never on what ran before, and leaves the
caller's random state untouched. Inside the loops
``torch.use_deterministic_algorithms(True)`` holds (the previous setting is
restored on exit); bit-identical weights also need the same number of torch
threads, which the result records.

**Devices.** The loops train the model on the device it is on: ``cpu`` or
``mps`` (Apple silicon GPU, for runs of several hours); build it on the CPU with
:func:`init_generator`, so that its initial weights do not depend on the
device, then move it with ``model.to(device)``. On ``mps`` the VAE's noise is
drawn by the global MPS generator, which the loops also save, seed from the
noise stream and restore. Weights depend on the device (and, on the CPU, on
the thread count), so every fit of one arm must run on the same device; the
result records it.

**The KL warm-up and early stopping.** The VAE's KL weight grows from 0 to
``beta`` over its first ``kl_warmup_epochs`` (50) epochs, so its validation
error is not comparable across those epochs: with almost no KL pressure the
reconstruction is at its best, and selecting the best epoch there would pick
a nearly unregularized model, not the VAE with the tuned ``beta``. The loops
therefore look at the validation error (best epoch and patience) and at the
convergence rule only from epoch ``kl_warmup_epochs`` on, when the full
``beta`` applies. Models without a warm-up (the pathway autoencoder) are
monitored from epoch 0.

**Divergence.** A non-finite training loss or validation error stops the fit
(``diverged=True``) and restores the best weights seen, or the initial ones if
there are none; the caller decides what a diverged fit means (for tuning, a
failed trial).

All epochs are counted from 0, as in :func:`tfm.models.vae.kl_warmup_beta`.
Results hold counts and errors, never patient identifiers.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from tfm.utils.logging import get_logger

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.int64]
FoldKey = tuple[int, int, int | None]

# --- Fixed values (architectures, equal treatment of the arms and
# the stability analysis; ADR-0022 item 8). The configs
# (`configs/model/*.yaml`) hold the same values; these are the defaults of
# the settings and what the tests check the configs against.
BATCH_SIZES: Final[tuple[int, ...]] = (32, 64)
"""Batch sizes ADR-0022 allows."""
MAX_EPOCHS: Final[int] = 200
"""Epoch cap of :func:`train_representation`."""
PATIENCE: Final[int] = 20
"""Epochs without improvement before early stopping."""
VALIDATION_FRACTION: Final[float] = 0.15
"""Share of the training rows held out for early stopping."""
CONVERGENCE_TOL: Final[float] = 1e-5
"""Relative change of the training objective that counts as converged."""
CONVERGENCE_WINDOW: Final[int] = 50
"""Epochs over which the relative change is measured."""
CONVERGENCE_MAX_EPOCHS: Final[int] = 2000
"""Epoch cap of :func:`train_to_convergence`."""
SUPPORTED_DEVICE_TYPES: Final[tuple[str, ...]] = ("cpu", "mps")
"""Devices the loops can seed and isolate (module docstring, Devices)."""

# Tag that separates the early-stopping split's random stream from every other
# stream derived from the global seed (the runner's derive (seed, rep, ...)).
_SPLIT_STREAM: Final[int] = 504
# Number of streams of a model seed: initialization, batch order, noise.
_N_STREAMS: Final[int] = 3


# -----------------------------------------------------------------------------
# What the loops need from a model.
# -----------------------------------------------------------------------------


class LossTerms(Protocol):
    """The loss of a model on one batch (``PathwayAELoss``, ``VAELoss``)."""

    @property
    def total(self) -> torch.Tensor:
        """The training objective, differentiable."""
        ...

    @property
    def reconstruction(self) -> torch.Tensor:
        """Mean squared reconstruction error, without penalties."""
        ...


@runtime_checkable
class RepresentationModel(Protocol):
    """Interface of the representation models (pathway autoencoder and VAE)."""

    def loss(self, x: torch.Tensor) -> LossTerms:
        """Training loss on a batch."""
        ...

    def reconstruction_error(self, x: npt.ArrayLike | torch.Tensor) -> float:
        """Validation criterion: reconstruction error in evaluation mode."""
        ...

    def latents(self, x: npt.ArrayLike | torch.Tensor) -> npt.NDArray[Any]:
        """Representation of each row."""
        ...


@runtime_checkable
class SupportsEpoch(Protocol):
    """A model whose loss depends on the epoch (the VAE's KL warm-up)."""

    kl_warmup_epochs: int

    def set_epoch(self, epoch: int | None) -> None:
        """Tell the model the current epoch; ``None`` after training."""
        ...


def _as_representation(model: nn.Module) -> RepresentationModel:
    """Check that ``model`` is a module with the representation interface."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch module; got {type(model).__name__}")
    if not isinstance(model, RepresentationModel):
        raise TypeError(
            f"{type(model).__name__} lacks loss, reconstruction_error or latents"
        )
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("model has no trainable parameter")
    return cast(RepresentationModel, model)


def monitor_start(model: nn.Module) -> int:
    """First epoch whose validation error or loss the loops look at.

    ``kl_warmup_epochs`` for a model with a KL warm-up (module docstring), 0
    otherwise.
    """
    if isinstance(model, SupportsEpoch):
        return int(model.kl_warmup_epochs)
    return 0


def _set_epoch(model: nn.Module, epoch: int | None) -> None:
    if isinstance(model, SupportsEpoch):
        model.set_epoch(epoch)


# -----------------------------------------------------------------------------
# Settings.
# -----------------------------------------------------------------------------


def _check_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError(f"batch_size must be an integer; got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size!r}")


def _check_lr(lr: float) -> None:
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and > 0; got {lr!r}")


def _check_count(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")


@dataclass(frozen=True)
class EarlyStoppingSettings:
    """Optimization settings of :func:`train_representation`.

    Attributes:
        lr: Adam learning rate (tuned in ``[1e-4, 1e-2]``).
        batch_size: Rows per batch (32 or 64 per ADR-0022; any positive
            integer is accepted, for tests).
        max_epochs: Epoch cap (200).
        patience: Epochs without improvement of the validation error before
            stopping (20).
        validation_fraction: Share of the training rows held out (0.15).
    """

    lr: float
    batch_size: int
    max_epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    validation_fraction: float = VALIDATION_FRACTION

    def __post_init__(self) -> None:
        _check_lr(self.lr)
        _check_batch_size(self.batch_size)
        _check_count("max_epochs", self.max_epochs, 1)
        _check_count("patience", self.patience, 1)
        _check_fraction(self.validation_fraction)

    @classmethod
    def from_config(
        cls,
        model_cfg: Mapping[str, Any],
        *,
        lr: float | None = None,
        batch_size: int | None = None,
    ) -> EarlyStoppingSettings:
        """Settings from ``configs/model/pathway_ae.yaml`` or ``vae.yaml``.

        Args:
            model_cfg: The ``model`` node (keys ``lr``, ``batch_size``,
                ``max_epochs``, ``early_stopping_patience``,
                ``validation_fraction``).
            lr: Tuned value; the config's if ``None``.
            batch_size: Tuned value; the config's if ``None``.
        """
        return cls(
            lr=float(model_cfg["lr"] if lr is None else lr),
            batch_size=int(
                model_cfg["batch_size"] if batch_size is None else batch_size
            ),
            max_epochs=int(model_cfg["max_epochs"]),
            patience=int(model_cfg["early_stopping_patience"]),
            validation_fraction=float(model_cfg["validation_fraction"]),
        )


@dataclass(frozen=True)
class ConvergenceSettings:
    """Optimization settings of :func:`train_to_convergence`.

    Attributes:
        lr: Adam learning rate (the value chosen for prediction).
        batch_size: Rows per batch (idem).
        tol: Relative change of the training objective over ``window``
            epochs below which the fit has converged (1e-5).
        window: Epochs over which the change is measured (50).
        max_epochs: Epoch cap (2,000).
    """

    lr: float
    batch_size: int
    tol: float = CONVERGENCE_TOL
    window: int = CONVERGENCE_WINDOW
    max_epochs: int = CONVERGENCE_MAX_EPOCHS

    def __post_init__(self) -> None:
        _check_lr(self.lr)
        _check_batch_size(self.batch_size)
        if not math.isfinite(self.tol) or self.tol < 0:
            raise ValueError(f"tol must be finite and >= 0; got {self.tol!r}")
        _check_count("window", self.window, 1)
        _check_count("max_epochs", self.max_epochs, 1)

    @classmethod
    def from_config(
        cls,
        model_cfg: Mapping[str, Any],
        *,
        lr: float | None = None,
        batch_size: int | None = None,
    ) -> ConvergenceSettings:
        """Settings from ``configs/model/pathway_ae.yaml``.

        Args:
            model_cfg: The ``model`` node, with ``lr``, ``batch_size`` and the
                block ``convergence`` (``tol``, ``window``, ``max_epochs``).
            lr: The value chosen for prediction; the config's if ``None``.
            batch_size: Idem.

        Raises:
            ValueError: If the config has no ``convergence`` block.
        """
        if "convergence" not in model_cfg:
            raise ValueError(
                "the model config has no `convergence` block (only "
                "configs/model/pathway_ae.yaml trains to convergence)"
            )
        block = model_cfg["convergence"]
        return cls(
            lr=float(model_cfg["lr"] if lr is None else lr),
            batch_size=int(
                model_cfg["batch_size"] if batch_size is None else batch_size
            ),
            tol=float(block["tol"]),
            window=int(block["window"]),
            max_epochs=int(block["max_epochs"]),
        )


# -----------------------------------------------------------------------------
# Seeds and the early-stopping split.
# -----------------------------------------------------------------------------


class SeedStreams(NamedTuple):
    """The three random streams of a model seed (module docstring, Seeds)."""

    init: int
    """Seed of the model's initialization generator."""
    batches: int
    """Seed of the batch-order generator."""
    noise: int
    """Seed of the global torch generator during training (VAE noise)."""


def _check_seed(seed: int, name: str = "seed") -> None:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise ValueError(f"{name} must be an integer >= 0; got {seed!r}")


def seed_streams(seed: int) -> SeedStreams:
    """Derive the initialization, batch and noise seeds of a model seed.

    Args:
        seed: Model seed, an integer >= 0 (0 to 4 for prediction, 0 to 9 for
            stability).

    Returns:
        Three 63-bit seeds from independent children of
        ``numpy.random.SeedSequence(seed)``.
    """
    _check_seed(seed)
    children = np.random.SeedSequence(int(seed)).spawn(_N_STREAMS)
    values = [
        int(child.generate_state(1, dtype=np.uint64)[0]) & (2**63 - 1)
        for child in children
    ]
    return SeedStreams(*values)


def init_generator(seed: int) -> torch.Generator:
    """CPU generator for building a model with the given model seed.

    Pass it as ``generator=`` to :class:`~tfm.models.pathway_ae.PathwayAutoencoder`
    or :class:`~tfm.models.vae.VAE` (or their ``from_config``): the model's
    initialization then depends on the seed only, and the same seed gives the
    same start to every mask.
    """
    return torch.Generator().manual_seed(seed_streams(seed).init)


def _check_fraction(fraction: float) -> None:
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError(f"validation_fraction must be in (0, 1); got {fraction!r}")


def _check_fold_key(fold_key: Sequence[int | None]) -> FoldKey:
    if len(fold_key) != 3:
        raise ValueError(f"fold_key must be (rep, outer, inner); got {fold_key!r}")
    rep, outer, inner = fold_key
    _check_count("fold_key rep", cast(int, rep), 1)
    _check_count("fold_key outer", cast(int, outer), 0)
    if inner is not None:
        _check_count("fold_key inner", inner, 0)
    return (int(cast(int, rep)), int(cast(int, outer)), inner)


def validation_size(n: int, fraction: float) -> int:
    """Rows held out for early stopping: ``ceil(fraction * n)``.

    The ceiling is scikit-learn's convention for a test share
    (``StratifiedShuffleSplit``); the product is rounded to 9 decimals first,
    so a floating-point excess (``0.15 * 180 = 27.000000000000004``) does not
    add a row. 41 of 271 rows (outer train) and 27 or 28 of 180 to 182 (inner
    train).
    """
    _check_fraction(fraction)
    _check_count("n", n, 2)
    return min(max(1, math.ceil(round(fraction * n, 9))), n - 1)


def _allocate(counts: npt.NDArray[np.int64], total: int) -> npt.NDArray[np.int64]:
    """Split ``total`` over strata in proportion to ``counts`` (largest remainder).

    Ties in the remainder go to the stratum listed first (non-events), so the
    allocation is a function of the counts only.
    """
    exact = total * counts / counts.sum()
    allocation: npt.NDArray[np.int64] = np.floor(exact).astype(np.int64)
    remainder = total - int(allocation.sum())
    order = np.argsort(-(exact - allocation), kind="stable")
    allocation[order[:remainder]] += 1
    return allocation


def early_stopping_split(
    events: npt.ArrayLike,
    fold_key: Sequence[int | None],
    *,
    base_seed: int,
    fraction: float = VALIDATION_FRACTION,
) -> tuple[IndexArray, IndexArray]:
    """Rows of a training fold held out for early stopping.

    The split is stratified by event and is a function of the fold only:
    ``fold_key`` = (repetition, outer fold, inner fold or ``None``), the global
    seed and the events of the rows (their number and order). It never
    depends on the model seed, the mask or the proteome, so every seed and
    every mask of a fold use the same rows (equal treatment of the arms).

    Args:
        events: Event indicator of each training row (bool or 0/1), in the
            row order of the training matrix.
        fold_key: ``(rep, outer, inner)``, as :attr:`FoldData.fold_key`
            (``inner`` is ``None`` on the outer level).
        base_seed: The global seed (``cfg.seed``).
        fraction: Share held out (:func:`validation_size`).

    Returns:
        ``(fit_index, val_index)``: sorted positions of the rows used to fit
        and of the rows held out; together they are ``0 .. n - 1``.

    Raises:
        ValueError: If ``events`` is not a 1-D vector of booleans or 0/1, has
            fewer than two rows, or an argument is out of range.
    """
    rep, outer, inner = _check_fold_key(fold_key)
    _check_seed(base_seed, "base_seed")
    raw = np.asarray(events)
    if raw.ndim != 1:
        raise ValueError(f"events must be 1-D; got shape {raw.shape}")
    if raw.dtype != np.bool_:
        if not np.isin(raw, (0, 1)).all():
            raise ValueError("events must be booleans or 0/1")
    flags = raw.astype(bool)
    n = int(flags.size)
    n_val = validation_size(n, fraction)
    strata = [np.flatnonzero(~flags), np.flatnonzero(flags)]
    counts = np.array([s.size for s in strata], dtype=np.int64)
    allocation = _allocate(counts, n_val)
    level = 0 if inner is None else inner + 1
    rng = np.random.default_rng(
        np.random.SeedSequence([int(base_seed), _SPLIT_STREAM, rep, outer, level])
    )
    held_out = [
        rng.permutation(rows)[:k] for rows, k in zip(strata, allocation, strict=True)
    ]
    val_index = np.sort(np.concatenate(held_out)).astype(np.int64)
    in_val = np.zeros(n, dtype=bool)
    in_val[val_index] = True
    fit_index = np.flatnonzero(~in_val).astype(np.int64)
    return fit_index, val_index


# -----------------------------------------------------------------------------
# Results.
# -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RepresentationFit:
    """What :func:`train_representation` reports about one fit.

    Attributes:
        fold_key: The fold of the early-stopping split.
        seed: The model seed.
        fit_index: Positions of the training rows that were fitted.
        val_index: Positions of the rows held out for early stopping.
        best_epoch: Epoch whose weights the model ends with; -1 if no epoch
            was monitored (a fit that diverged first).
        best_val_error: Validation error of that epoch (``inf`` if none).
        n_epochs: Epochs started (a diverged epoch counts).
        stopped_early: The patience ran out before ``max_epochs``.
        diverged: A loss or validation error was not finite.
        monitor_from: First monitored epoch (:func:`monitor_start`).
        train_loss: Mean training objective of each epoch (over its batches).
        val_error: Validation error after each epoch.
        latent_variance: Variance (``ddof=0``) of each latent column over the
            fitted rows, with the final weights: near 0 flags a dead or
            collapsed node (the prediction arms log the share).
        n_steps: Optimizer steps taken.
        seconds: Wall time of the fit.
        threads: ``torch.get_num_threads()`` during the fit.
        device: Device type the model was trained on (``cpu`` or ``mps``).
    """

    fold_key: FoldKey
    seed: int
    fit_index: IndexArray
    val_index: IndexArray
    best_epoch: int
    best_val_error: float
    n_epochs: int
    stopped_early: bool
    diverged: bool
    monitor_from: int
    train_loss: FloatArray
    val_error: FloatArray
    latent_variance: FloatArray
    n_steps: int
    seconds: float
    threads: int
    device: str = "cpu"

    @property
    def n_fit(self) -> int:
        """Number of fitted rows."""
        return int(self.fit_index.size)

    @property
    def n_val(self) -> int:
        """Number of held-out rows."""
        return int(self.val_index.size)

    def summary(self) -> dict[str, Any]:
        """Aggregates for logs and tables (no patient identifier)."""
        return {
            "n_fit": self.n_fit,
            "n_val": self.n_val,
            "best_epoch": self.best_epoch,
            "best_val_error": self.best_val_error,
            "n_epochs": self.n_epochs,
            "stopped_early": self.stopped_early,
            "diverged": self.diverged,
            "n_steps": self.n_steps,
            "seconds": self.seconds,
            "threads": self.threads,
            "device": self.device,
        }


@dataclass(frozen=True, eq=False)
class ConvergenceFit:
    """What :func:`train_to_convergence` reports about one fit.

    Attributes:
        seed: The model seed.
        final_loss: Training objective on the whole training fold after the
            last epoch (evaluation mode; ``nan`` if the fit diverged).
        final_reconstruction: Its reconstruction part.
        n_epochs: Epochs started (a diverged epoch counts).
        converged: The rule was met before ``max_epochs``.
        diverged: A loss was not finite.
        relative_change: ``|L_e - L_{e-window}| / |L_{e-window}|`` at the
            last epoch, ``nan`` if not defined yet.
        monitor_from: First epoch the rule looks at (:func:`monitor_start`).
        losses: Training objective after each epoch.
        latent_variance: As in :class:`RepresentationFit`, over all rows
            (empty if the fit diverged).
        n_steps: Optimizer steps taken.
        seconds: Wall time of the fit.
        threads: ``torch.get_num_threads()`` during the fit.
        device: Device type the model was trained on (``cpu`` or ``mps``).
    """

    seed: int
    final_loss: float
    final_reconstruction: float
    n_epochs: int
    converged: bool
    diverged: bool
    relative_change: float
    monitor_from: int
    losses: FloatArray
    latent_variance: FloatArray
    n_steps: int
    seconds: float
    threads: int
    device: str = "cpu"

    def summary(self) -> dict[str, Any]:
        """Aggregates for logs and tables (no patient identifier)."""
        return {
            "final_loss": self.final_loss,
            "final_reconstruction": self.final_reconstruction,
            "n_epochs": self.n_epochs,
            "converged": self.converged,
            "diverged": self.diverged,
            "relative_change": self.relative_change,
            "n_steps": self.n_steps,
            "seconds": self.seconds,
            "threads": self.threads,
            "device": self.device,
        }


# -----------------------------------------------------------------------------
# The convergence rule.
# -----------------------------------------------------------------------------


def relative_change(losses: Sequence[float], window: int) -> float:
    """``|L_e - L_{e-window}| / |L_{e-window}|`` for the last epoch ``e``.

    ``nan`` while fewer than ``window + 1`` losses exist or a value is not
    finite; 0 if both are 0 and ``inf`` if only the earlier one is.
    """
    _check_count("window", window, 1)
    if len(losses) <= window:
        return math.nan
    current, previous = float(losses[-1]), float(losses[-1 - window])
    if not (math.isfinite(current) and math.isfinite(previous)):
        return math.nan
    if previous == 0.0:
        return 0.0 if current == 0.0 else math.inf
    return abs(current - previous) / abs(previous)


def convergence_reached(
    losses: Sequence[float], *, tol: float, window: int, start: int = 0
) -> bool:
    """Whether the last loss meets the convergence rule.

    The rule: the relative change of the training objective over ``window``
    epochs is below ``tol``, ``|L_e - L_{e-window}| < tol * |L_{e-window}|``,
    where ``L_e`` is the loss after epoch ``e`` (``losses[e]``). Both epochs
    must be monitored (``e - window >= start``; ``start`` is the end of the
    KL warm-up for the VAE, 0 otherwise).
    """
    _check_count("start", start, 0)
    epoch = len(losses) - 1
    if epoch - window < start:
        return False
    change = relative_change(losses, window)
    return math.isfinite(change) and change < tol


def first_converged_epoch(
    losses: Sequence[float], *, tol: float, window: int, start: int = 0
) -> int | None:
    """First epoch at which :func:`convergence_reached` holds, or ``None``."""
    for epoch in range(len(losses)):
        if convergence_reached(
            losses[: epoch + 1], tol=tol, window=window, start=start
        ):
            return epoch
    return None


# -----------------------------------------------------------------------------
# Shared machinery.
# -----------------------------------------------------------------------------


def check_device(device: torch.device | str) -> torch.device:
    """The device as a :class:`torch.device`, if the loops can train on it.

    Raises:
        ValueError: If its type is not in :data:`SUPPORTED_DEVICE_TYPES`.
    """
    resolved = torch.device(device)
    if resolved.type not in SUPPORTED_DEVICE_TYPES:
        raise ValueError(
            f"the training loops support the devices {SUPPORTED_DEVICE_TYPES}; "
            f"got {resolved.type!r}"
        )
    return resolved


@contextmanager
def _training_context(noise_seed: int, device: torch.device) -> Iterator[None]:
    """Deterministic algorithms and private, seeded global generators.

    The global CPU generator is forked (restored on exit) and seeded from
    ``noise_seed``. On ``mps`` the global MPS generator, which draws the VAE's
    noise there, is saved, seeded from ``noise_seed`` and restored too. The
    deterministic-algorithms setting is restored on exit.
    """
    device = check_device(device)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    torch.use_deterministic_algorithms(True)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(noise_seed)
            if mps_state is not None:
                torch.mps.manual_seed(noise_seed)
            yield
    finally:
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _reference_parameter(model: nn.Module) -> torch.Tensor:
    return next(p for p in model.parameters() if p.is_floating_point())


def _as_tensor(model: nn.Module, x: npt.ArrayLike | torch.Tensor) -> torch.Tensor:
    """The training matrix as a tensor of the model's dtype and device."""
    reference = _reference_parameter(model)
    if isinstance(x, torch.Tensor):
        tensor = x.detach().to(device=reference.device, dtype=reference.dtype)
    else:
        tensor = torch.tensor(
            np.asarray(x), dtype=reference.dtype, device=reference.device
        )
    if tensor.ndim != 2 or tensor.shape[0] < 2:
        raise ValueError(
            f"X_train must be 2-D with at least two rows; got shape "
            f"{tuple(tensor.shape)}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("X_train holds NaN or infinite values")
    return tensor


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _run_epoch(
    rep: RepresentationModel,
    x: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[float, int]:
    """One pass over the rows of ``x`` in a random order.

    Returns:
        The mean training objective over the rows (each batch weighted by its
        size; ``nan`` if a batch loss was not finite, in which case the epoch
        stops before stepping on it) and the number of optimizer steps.
    """
    n = int(x.shape[0])
    order = torch.randperm(n, generator=generator).to(x.device)
    total, steps = 0.0, 0
    for start in range(0, n, batch_size):
        batch = x.index_select(0, order[start : start + batch_size])
        optimizer.zero_grad(set_to_none=True)
        loss = rep.loss(batch).total
        value = float(loss.item())
        if not math.isfinite(value):
            return math.nan, steps
        torch.autograd.backward(loss)
        optimizer.step()
        total += value * int(batch.shape[0])
        steps += 1
    return total / n, steps


def _objective(
    model: nn.Module, rep: RepresentationModel, x: torch.Tensor
) -> tuple[float, float]:
    """Training objective and reconstruction on ``x``, evaluation mode."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            terms = rep.loss(x)
            return float(terms.total.item()), float(terms.reconstruction.item())
    finally:
        model.train(was_training)


def _latent_variance(rep: RepresentationModel, x: torch.Tensor) -> FloatArray:
    latents = np.asarray(rep.latents(x), dtype=np.float64)
    variance: FloatArray = latents.var(axis=0)
    return variance


# -----------------------------------------------------------------------------
# The loops.
# -----------------------------------------------------------------------------


def train_representation(
    model: nn.Module,
    X_train: npt.ArrayLike | torch.Tensor,
    events: npt.ArrayLike,
    *,
    fold_key: Sequence[int | None],
    seed: int,
    base_seed: int,
    settings: EarlyStoppingSettings,
) -> RepresentationFit:
    """Fit a representation model with early stopping (prediction).

    The rows of :func:`early_stopping_split` are held out; the model is fitted
    on the others with Adam (no weight decay of its own: the penalties are in
    the model's loss) and is validated after every epoch with
    ``model.reconstruction_error`` on the held-out rows. From epoch
    :func:`monitor_start` on, the epoch with the lowest validation error is
    kept, and the fit stops once ``settings.patience`` epochs pass without a
    strictly lower error, or at ``settings.max_epochs``. The model is
    modified in place and ends with the weights of its best epoch, in
    evaluation mode (and ``set_epoch(None)`` for the VAE).

    Args:
        model: A :class:`RepresentationModel` module, already built (seed its
            initialization with :func:`init_generator`). Not the test fold:
            the loop only ever sees ``X_train``.
        X_train: The training fold's matrix, ``(n, n_features)``: a numpy
            array, a pandas frame (as :func:`fold_matrices` returns) or a
            tensor; converted to the model's dtype.
        events: Event indicator of each row of ``X_train`` (the
            stratification of the split; nothing else reads it).
        fold_key: ``(rep, outer, inner)`` of the training fold.
        seed: Model seed (batch order and VAE noise; :func:`seed_streams`).
        base_seed: The global seed (``cfg.seed``), for the split.
        settings: Learning rate, batch size, epochs, patience and fraction.

    Returns:
        The fit's report (:class:`RepresentationFit`).

    Raises:
        TypeError: If ``model`` lacks the interface.
        ValueError: If the inputs are inconsistent or not finite.
    """
    rep = _as_representation(model)
    key = _check_fold_key(fold_key)
    _check_seed(seed)
    x = _as_tensor(model, X_train)
    flags = np.asarray(events)
    if flags.ndim != 1 or flags.size != x.shape[0]:
        raise ValueError(
            f"events must have one entry per row of X_train ({x.shape[0]}); got "
            f"shape {flags.shape}"
        )
    fit_index, val_index = early_stopping_split(
        flags, key, base_seed=base_seed, fraction=settings.validation_fraction
    )
    device_fit = torch.from_numpy(fit_index).to(x.device)
    device_val = torch.from_numpy(val_index).to(x.device)
    x_fit, x_val = x.index_select(0, device_fit), x.index_select(0, device_val)
    streams = seed_streams(seed)
    start = monitor_start(model)
    if start >= settings.max_epochs:
        raise ValueError(
            f"max_epochs ({settings.max_epochs}) leaves no epoch after the KL "
            f"warm-up ({start})"
        )

    t0 = time.perf_counter()
    train_loss: list[float] = []
    val_error: list[float] = []
    best_epoch, best_error = -1, math.inf
    best_state: dict[str, torch.Tensor] | None = None
    initial_state = _snapshot(model)
    stopped_early = diverged = False
    n_steps = n_epochs = 0
    with _training_context(streams.noise, x.device):
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
        batches = torch.Generator().manual_seed(streams.batches)
        for epoch in range(settings.max_epochs):
            n_epochs = epoch + 1
            _set_epoch(model, epoch)
            model.train()
            loss, steps = _run_epoch(
                rep, x_fit, optimizer, settings.batch_size, batches
            )
            n_steps += steps
            if not math.isfinite(loss):
                diverged = True
                break
            error = rep.reconstruction_error(x_val)
            train_loss.append(loss)
            val_error.append(error)
            if not math.isfinite(error):
                diverged = True
                break
            if epoch < start:
                continue
            if error < best_error:
                best_epoch, best_error = epoch, error
                best_state = _snapshot(model)
            elif epoch - best_epoch >= settings.patience:
                stopped_early = True
                break
        model.load_state_dict(best_state if best_state is not None else initial_state)
        _set_epoch(model, None)
        model.eval()
        variance = _latent_variance(rep, x_fit)
    threads = torch.get_num_threads()
    fit = RepresentationFit(
        fold_key=key,
        seed=int(seed),
        fit_index=fit_index,
        val_index=val_index,
        best_epoch=best_epoch,
        best_val_error=best_error,
        n_epochs=n_epochs,
        stopped_early=stopped_early,
        diverged=diverged,
        monitor_from=start,
        train_loss=np.asarray(train_loss, dtype=np.float64),
        val_error=np.asarray(val_error, dtype=np.float64),
        latent_variance=variance,
        n_steps=n_steps,
        seconds=time.perf_counter() - t0,
        threads=threads,
        device=x.device.type,
    )
    logger.debug(
        "Representation fit %s seed %d: %d/%d rows, %d epochs (best %d, "
        "error %.6g), early stop %s, diverged %s, %.1f s.",
        key,
        seed,
        fit.n_fit,
        fit.n_val,
        fit.n_epochs,
        best_epoch,
        best_error,
        stopped_early,
        diverged,
        fit.seconds,
    )
    return fit


def train_to_convergence(
    model: nn.Module,
    X_train: npt.ArrayLike | torch.Tensor,
    *,
    seed: int,
    settings: ConvergenceSettings,
) -> ConvergenceFit:
    """Fit a representation model to convergence (stability).

    Every row of ``X_train`` is fitted (no held-out share) with Adam. After
    each epoch the training objective ``model.loss(X_train).total`` is
    evaluated on all rows in evaluation mode (deterministic: no dropout, and
    ``z = mu`` for the VAE), and the fit stops at the first epoch where
    :func:`convergence_reached` holds, or at ``settings.max_epochs``. The model
    ends in evaluation mode with its last weights.

    Args:
        model: A :class:`RepresentationModel` module, already built.
        X_train: The whole training fold, ``(n, n_features)``.
        seed: Model seed (batch order and VAE noise).
        settings: Learning rate, batch size, tolerance, window and cap.

    Returns:
        The fit's report; ``final_loss`` is the objective after the last
        epoch (the final loss is stored and compared between masks).
    """
    rep = _as_representation(model)
    _check_seed(seed)
    x = _as_tensor(model, X_train)
    streams = seed_streams(seed)
    start = monitor_start(model)

    t0 = time.perf_counter()
    losses: list[float] = []
    reconstruction = math.nan
    converged = diverged = False
    n_steps = n_epochs = 0
    with _training_context(streams.noise, x.device):
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
        batches = torch.Generator().manual_seed(streams.batches)
        for epoch in range(settings.max_epochs):
            n_epochs = epoch + 1
            _set_epoch(model, epoch)
            model.train()
            loss, steps = _run_epoch(rep, x, optimizer, settings.batch_size, batches)
            n_steps += steps
            if not math.isfinite(loss):
                diverged = True
                break
            total, reconstruction = _objective(model, rep, x)
            losses.append(total)
            if not math.isfinite(total):
                diverged = True
                break
            if convergence_reached(
                losses, tol=settings.tol, window=settings.window, start=start
            ):
                converged = True
                break
        _set_epoch(model, None)
        model.eval()
        variance = _latent_variance(rep, x) if not diverged else np.full(0, np.nan)
    fit = ConvergenceFit(
        seed=int(seed),
        final_loss=losses[-1] if losses and not diverged else math.nan,
        final_reconstruction=reconstruction if not diverged else math.nan,
        n_epochs=n_epochs,
        converged=converged,
        diverged=diverged,
        relative_change=relative_change(losses, settings.window),
        monitor_from=start,
        losses=np.asarray(losses, dtype=np.float64),
        latent_variance=variance,
        n_steps=n_steps,
        seconds=time.perf_counter() - t0,
        threads=torch.get_num_threads(),
        device=x.device.type,
    )
    logger.debug(
        "Convergence fit seed %d: %d epochs, converged %s, final loss %.8g, " "%.1f s.",
        seed,
        fit.n_epochs,
        converged,
        fit.final_loss,
        fit.seconds,
    )
    return fit
