"""Variational autoencoder, the opaque reference without prior.

ADR-0017 item 2 (the arm ``vae_cox``) and ADR-0022 item 13 (the VAE keeps its
dropout and weight decay). The input ``x`` is the
preprocessed proteome of a fold, all ``n_features`` columns (7,005), with no
mask and no split into groups.

.. code-block:: text

    h      = dropout(act(x @ W_1 + b_1))           n_features -> hidden_dim (256)
    mu     = h @ W_mu + b_mu                       hidden_dim -> d
    logvar = min(h @ W_lv + b_lv, LOGVAR_MAX)      hidden_dim -> d
    z      = mu + exp(logvar / 2) * eps            eps ~ N(0, I); z = mu in eval mode
    g      = dropout(act(z @ W_3 + b_3))           d -> hidden_dim
    x^     = g @ W_4 + b_4                         hidden_dim -> n_features

The decoder mirrors the encoder (``d -> 256 -> 7,005``), ``act`` is ReLU
(``elu`` is the only alternative), and ``mu`` is the representation that the
Cox head receives (:meth:`VAE.latents`).

**Loss.** With a Gaussian likelihood of unit variance, ``p(x | z) =
N(x^, I)``, the negative ELBO of one patient is
``1/2 ||x - x^||^2 + beta * KL(q(z | x) || N(0, I)) + (p / 2) log(2 pi)``.
The model minimizes it divided by ``p / 2`` (a constant, so the same
minimizer), which puts it on the scale of the pathway autoencoder's loss:

.. code-block:: text

    reconstruction = mean over patients and the p proteins of (x - x^)**2
    kl             = mean over patients of sum_k 1/2 (mu_k^2 + s_k^2 - 1 - log s_k^2)
    total          = reconstruction + (2 * beta_t / p) * kl + weight_decay * l2
    l2             = sum of the squared entries of the five weight matrices

so ``(p / 2) * (reconstruction + (2 * beta / p) * kl)`` is the negative ELBO
up to its constant. The unit variance is that of every protein after the
train z-score; a different fixed variance would only rescale ``beta``.

**Warm-up.** ``beta_t = beta * min(1, epoch / kl_warmup_epochs)`` with the
epoch counted from 0 (:func:`kl_warmup_beta`): 0 in the first epoch, ``beta``
from epoch ``kl_warmup_epochs`` (50) on. The training loop tells the model the
epoch with :meth:`VAE.set_epoch`; without it the full ``beta`` applies.

**Weight decay** is the L2 penalty ``weight_decay * l2`` inside the loss, on
the weight matrices only (never the biases), the counterpart of the
autoencoder's ``l2_lambda`` (ADR-0022 item 13). With plain Adam it is the
classical coupled weight decay (``Adam(weight_decay=2 * weight_decay)`` on the
weights), not AdamW's decoupled decay; the optimizer itself takes none.

**Training and evaluation modes.** In training mode the forward pass draws
``eps`` and the dropout masks from the global torch generator. In evaluation
mode ``z = mu`` and dropout is off, so the pass is deterministic and draws
nothing. :meth:`VAE.latents`, :meth:`VAE.reconstruct`,
:meth:`VAE.reconstruction_error` and :meth:`VAE.diagnostics` always evaluate
in that mode and then restore the previous one: the validation error that
early stopping and the search minimize is the error of the reconstruction from
``mu``, over the 7,005 proteins, on the same per-entry scale as the pathway
autoencoder's, so the two can be compared.

**Initialization.** Every weight matrix is Xavier uniform,
``U(-a, a)`` with ``a = sqrt(6 / (n_in + n_out))``, and every bias 0: the rule
of the autoencoder's dense block. The five layers are drawn from
five generators whose seeds are the first five integers of the model's
generator (the global torch generator by default), so the start of a layer
depends on the seed and on its own shape only (the first encoder layer and the
last decoder layer start identically whatever ``d``). The layers skip torch's
default initialization, so building a model takes exactly those five integers
from the global generator, and nothing with an explicit ``generator``.

**Numerical guard.** The log-variance is capped at :data:`LOGVAR_MAX`, so
``exp(logvar)`` cannot overflow; a posterior variance ``e^20`` times the
prior's is never useful, so the cap does not bind in practice. There is no
lower cap: ``exp`` of a very negative value underflows to 0 without NaN, and a
lower cap would freeze the gradient of a collapsing dimension.

The architecture (sizes, ``mu`` as the representation, the warm-up and the
squared error) is preregistered; the hidden activation, the place of dropout,
the unit observation variance, the scale of the loss, the weight decay as an
L2 penalty on the weights, the linear per-epoch warm-up, the initialization
and the cap were fixed when the model was written, together with the batch
size and the search ranges of ``configs/model/vae.yaml``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils import skip_init

HIDDEN_ACTIVATIONS: Final[tuple[str, ...]] = ("relu", "elu")
"""Activations of the two hidden layers; ``relu`` is the default."""

LOGVAR_MAX: Final[float] = 20.0
"""Upper cap of the log-variance (numerical guard, module docstring)."""

OBSERVATION_VARIANCE: Final[float] = 1.0
"""Variance of the Gaussian likelihood ``p(x | z)``: that of a z-scored protein."""

_N_LAYERS: Final[int] = 5  # encoder hidden, mu, logvar, decoder hidden, output


def kl_warmup_beta(epoch: int | None, beta: float, warmup_epochs: int) -> float:
    """Weight of the KL term in a given epoch (linear warm-up).

    Args:
        epoch: Epoch counted from 0, or ``None`` for "after the warm-up".
        beta: Final weight of the KL term.
        warmup_epochs: Number of epochs over which the weight grows from 0 to
            ``beta``; 0 means ``beta`` from the first epoch.

    Returns:
        ``beta * min(1, epoch / warmup_epochs)``: 0 in epoch 0 and ``beta``
        from epoch ``warmup_epochs`` on.

    Raises:
        ValueError: If ``epoch`` or ``warmup_epochs`` is negative or not an
            integer, or ``beta`` is negative or not finite.
    """
    if not math.isfinite(beta) or beta < 0:
        raise ValueError(f"beta must be finite and >= 0; got {beta!r}")
    if not _is_count(warmup_epochs):
        raise ValueError(
            f"warmup_epochs must be an integer >= 0; got {warmup_epochs!r}"
        )
    if epoch is None:
        return float(beta)
    if not _is_count(epoch):
        raise ValueError(f"epoch must be an integer >= 0 or None; got {epoch!r}")
    if warmup_epochs == 0 or epoch >= warmup_epochs:
        return float(beta)
    return float(beta) * epoch / warmup_epochs


def _is_count(value: object) -> bool:
    """True for a non-negative ``int`` that is not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class VAEOutput(NamedTuple):
    """Result of a forward pass of :class:`VAE`."""

    x_hat: torch.Tensor
    """Reconstruction, ``(n, n_features)``."""
    mu: torch.Tensor
    """Posterior mean, ``(n, d)``: the representation."""
    logvar: torch.Tensor
    """Posterior log-variance, ``(n, d)``, capped at :data:`LOGVAR_MAX`."""
    z: torch.Tensor
    """Latent code decoded: a draw in training mode, ``mu`` in eval mode."""


class VAELoss(NamedTuple):
    """Loss of :class:`VAE` and its parts (tensors are differentiable)."""

    total: torch.Tensor
    """``reconstruction + kl_weight * kl + weight_decay * l2``."""
    reconstruction: torch.Tensor
    """Squared error averaged over patients and proteins."""
    kl: torch.Tensor
    """KL divergence to ``N(0, I)`` in nats per patient (summed over ``d``)."""
    l2: torch.Tensor
    """Sum of the squared weights (biases excluded), not multiplied."""
    kl_beta: float
    """``beta_t`` of the current epoch (:func:`kl_warmup_beta`)."""
    kl_weight: float
    """``2 * beta_t / n_features``, the factor of ``kl`` in ``total``."""


class VAEDiagnostics(NamedTuple):
    """Collapse and dead-unit checks of a fitted :class:`VAE` (eval mode)."""

    mu_variance: npt.NDArray[np.float64]
    """Variance of each coordinate of ``mu`` over the rows (``ddof=0``), ``(d,)``.

    Near 0 means a collapsed dimension (the "active units" statistic).
    """
    kl_per_dimension: npt.NDArray[np.float64]
    """Mean KL of each latent dimension over the rows, ``(d,)``."""
    dead_hidden_encoder: float
    """Share of the encoder's hidden units that are 0 for every row."""
    dead_hidden_decoder: float
    """Share of the decoder's hidden units that are 0 for every row (from ``mu``)."""


def _uninitialized_linear(in_features: int, out_features: int) -> nn.Linear:
    """An ``nn.Linear`` whose parameters are allocated but not drawn."""
    # torch leaves this function untyped.
    layer: nn.Linear = skip_init(  # type: ignore[no-untyped-call]
        nn.Linear, in_features, out_features
    )
    return layer


def _layer_generators(generator: torch.Generator | None) -> list[torch.Generator]:
    """One generator per layer, seeded from the first draws of ``generator``."""
    seeds = torch.randint(0, 2**63 - 1, (_N_LAYERS,), generator=generator)
    return [torch.Generator().manual_seed(int(seed)) for seed in seeds]


class VAE(nn.Module):
    """Variational autoencoder over the whole proteome (module docstring).

    Args:
        n_features: Number of input proteins (7,005).
        latent_dim: Size ``d`` of the representation; tuned in {16, 32, 64}.
        hidden_dim: Width of the hidden layer of the encoder and the decoder.
        beta: Final weight of the KL term; tuned in {0.1, 1}.
        kl_warmup_epochs: Epochs over which ``beta_t`` grows from 0 to
            ``beta``.
        dropout: Dropout rate after each hidden layer, in ``[0, 1)``.
        weight_decay: Weight of the L2 penalty on the weight matrices.
        hidden_activation: ``"relu"`` (default) or ``"elu"``.
        generator: CPU generator of the initialization; the global torch
            generator if ``None`` (call ``set_all_seeds`` first).

    Attributes:
        encoder_hidden, mu_head, logvar_head, decoder_hidden, decoder_output:
            The five ``nn.Linear`` layers.
        encoder_dropout, decoder_dropout: The two dropout layers.

    Raises:
        ValueError: If a size or a setting is out of range.
    """

    n_features: int
    latent_dim: int
    hidden_dim: int
    beta: float
    kl_warmup_epochs: int
    dropout: float
    weight_decay: float
    hidden_activation: str
    encoder_hidden: nn.Linear
    mu_head: nn.Linear
    logvar_head: nn.Linear
    decoder_hidden: nn.Linear
    decoder_output: nn.Linear
    encoder_dropout: nn.Dropout
    decoder_dropout: nn.Dropout

    def __init__(
        self,
        n_features: int,
        *,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        beta: float = 1.0,
        kl_warmup_epochs: int = 50,
        dropout: float = 0.0,
        weight_decay: float = 0.0,
        hidden_activation: str = "relu",
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        for name, size in (
            ("n_features", n_features),
            ("latent_dim", latent_dim),
            ("hidden_dim", hidden_dim),
        ):
            if not _is_count(size) or size < 1:
                raise ValueError(f"{name} must be a positive integer; got {size!r}")
        # Validates beta and kl_warmup_epochs.
        kl_warmup_beta(None, beta, kl_warmup_epochs)
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1); got {dropout!r}")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError(
                f"weight_decay must be finite and >= 0; got {weight_decay!r}"
            )
        if hidden_activation not in HIDDEN_ACTIVATIONS:
            raise ValueError(
                f"hidden_activation must be one of {HIDDEN_ACTIVATIONS}; got "
                f"{hidden_activation!r}"
            )

        self.n_features = n_features
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.beta = float(beta)
        self.kl_warmup_epochs = kl_warmup_epochs
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.hidden_activation = hidden_activation
        self._epoch: int | None = None

        # Built without torch's default initialization, which would draw from
        # the global generator before `reset_parameters` replaces it.
        self.encoder_hidden = _uninitialized_linear(n_features, hidden_dim)
        self.mu_head = _uninitialized_linear(hidden_dim, latent_dim)
        self.logvar_head = _uninitialized_linear(hidden_dim, latent_dim)
        self.decoder_hidden = _uninitialized_linear(latent_dim, hidden_dim)
        self.decoder_output = _uninitialized_linear(hidden_dim, n_features)
        self.encoder_dropout = nn.Dropout(self.dropout)
        self.decoder_dropout = nn.Dropout(self.dropout)
        self.reset_parameters(generator)

    @classmethod
    def from_config(
        cls,
        model_cfg: Mapping[str, Any],
        n_features: int,
        *,
        latent_dim: int | None = None,
        beta: float | None = None,
        dropout: float | None = None,
        weight_decay: float | None = None,
        generator: torch.Generator | None = None,
    ) -> VAE:
        """Build the model from ``configs/model/vae.yaml``.

        Args:
            model_cfg: The ``model`` node of the config (keys ``hidden_dim``,
                ``latent_dim``, ``beta``, ``kl_warmup_epochs``, ``dropout``,
                ``weight_decay``, ``hidden_activation``).
            n_features: Number of input proteins.
            latent_dim: Tuned value; the config's if ``None``.
            beta: Tuned value; the config's if ``None``.
            dropout: Tuned value; the config's if ``None``.
            weight_decay: Tuned value; the config's if ``None``.
            generator: See the class.
        """
        return cls(
            n_features,
            latent_dim=int(
                model_cfg["latent_dim"] if latent_dim is None else latent_dim
            ),
            hidden_dim=int(model_cfg["hidden_dim"]),
            beta=float(model_cfg["beta"] if beta is None else beta),
            kl_warmup_epochs=int(model_cfg["kl_warmup_epochs"]),
            dropout=float(model_cfg["dropout"] if dropout is None else dropout),
            weight_decay=float(
                model_cfg["weight_decay"] if weight_decay is None else weight_decay
            ),
            hidden_activation=str(model_cfg["hidden_activation"]),
            generator=generator,
        )

    def _layers(self) -> tuple[nn.Linear, ...]:
        """The five linear layers, in the order of their generators."""
        return (
            self.encoder_hidden,
            self.mu_head,
            self.logvar_head,
            self.decoder_hidden,
            self.decoder_output,
        )

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw every weight again: Xavier uniform, biases 0.

        Args:
            generator: CPU generator; the global one if ``None``. Five integers
                are drawn from it, one seed per layer.
        """
        generators = _layer_generators(generator)
        with torch.no_grad():
            for layer, layer_generator in zip(self._layers(), generators, strict=True):
                nn.init.xavier_uniform_(layer.weight, generator=layer_generator)
                nn.init.zeros_(layer.bias)

    # ------------------------------------------------------------------
    # Warm-up.
    # ------------------------------------------------------------------

    @property
    def epoch(self) -> int | None:
        """Epoch set by :meth:`set_epoch`; ``None`` means after the warm-up."""
        return self._epoch

    def set_epoch(self, epoch: int | None) -> None:
        """Tell the model the current epoch (counted from 0) for the warm-up.

        ``None`` (the state of a new model) applies the full ``beta``. Not
        saved in the ``state_dict``: it is a state of the training loop.

        Raises:
            ValueError: If ``epoch`` is negative or not an integer.
        """
        kl_warmup_beta(epoch, self.beta, self.kl_warmup_epochs)
        self._epoch = epoch

    @property
    def kl_beta(self) -> float:
        """``beta_t`` of the current epoch."""
        return kl_warmup_beta(self._epoch, self.beta, self.kl_warmup_epochs)

    @property
    def kl_weight(self) -> float:
        """Factor of the KL term in the loss: ``2 * beta_t / n_features``.

        In general ``2 * sigma^2 * beta_t / n_features``, with ``sigma^2`` the
        observation variance (1 here): the negative ELBO multiplied by
        ``2 * sigma^2 / n_features``.
        """
        return 2.0 * OBSERVATION_VARIANCE * self.kl_beta / self.n_features

    # ------------------------------------------------------------------
    # Sizes.
    # ------------------------------------------------------------------

    @property
    def n_latent(self) -> int:
        """Size of the representation ``mu``: ``d``."""
        return self.latent_dim

    def parameter_counts(self) -> dict[str, int]:
        """Number of parameters, by part (every entry can change)."""
        encoder = sum(
            p.numel()
            for layer in (self.encoder_hidden, self.mu_head, self.logvar_head)
            for p in layer.parameters()
        )
        decoder = sum(
            p.numel()
            for layer in (self.decoder_hidden, self.decoder_output)
            for p in layer.parameters()
        )
        return {"encoder": encoder, "decoder": decoder, "total": encoder + decoder}

    @property
    def n_parameters(self) -> int:
        """Total of :meth:`parameter_counts`."""
        return self.parameter_counts()["total"]

    # ------------------------------------------------------------------
    # Forward pass and loss (torch).
    # ------------------------------------------------------------------

    def _activate(self, values: torch.Tensor) -> torch.Tensor:
        if self.hidden_activation == "elu":
            return functional.elu(values)
        return functional.relu(values)

    def _check_columns(self, x: torch.Tensor) -> None:
        if x.shape[-1] != self.n_features:
            raise ValueError(
                f"x must have {self.n_features} columns; got {x.shape[-1]}"
            )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mu, logvar)`` of ``x``, each ``(..., d)``.

        Dropout acts in training mode only.
        """
        self._check_columns(x)
        hidden = self.encoder_dropout(self._activate(self.encoder_hidden(x)))
        mu: torch.Tensor = self.mu_head(hidden)
        logvar = self.logvar_head(hidden).clamp(max=LOGVAR_MAX)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """``mu + exp(logvar / 2) * eps`` in training mode; ``mu`` in eval mode.

        ``eps`` is drawn from the global torch generator.
        """
        if not self.training:
            return mu
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Return the reconstruction of a latent code, ``(..., n_features)``."""
        hidden = self.decoder_dropout(self._activate(self.decoder_hidden(z)))
        x_hat: torch.Tensor = self.decoder_output(hidden)
        return x_hat

    def forward(self, x: torch.Tensor) -> VAEOutput:
        """Encode, draw the latent code and reconstruct.

        Args:
            x: Tensor ``(n, n_features)``.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return VAEOutput(self.decode(z), mu, logvar, z)

    def weight_penalty(self) -> torch.Tensor:
        """Sum of the squared entries of the five weight matrices (no biases)."""
        return torch.stack(
            [layer.weight.square().sum() for layer in self._layers()]
        ).sum()

    @staticmethod
    def kl_terms(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """KL of ``N(mu, exp(logvar))`` to ``N(0, 1)``, per entry (closed form)."""
        return 0.5 * (mu.square() + torch.exp(logvar) - 1.0 - logvar)

    def loss(self, x: torch.Tensor) -> VAELoss:
        """Training loss on a batch (module docstring, Loss).

        In training mode the reconstruction comes from one draw of ``z`` (the
        usual one-sample estimate of the ELBO); in eval mode from ``mu``.

        Args:
            x: Tensor ``(n, n_features)``.
        """
        out = self(x)
        reconstruction = (out.x_hat - x).square().mean()
        kl = self.kl_terms(out.mu, out.logvar).sum(dim=-1).mean()
        l2 = self.weight_penalty()
        kl_beta, kl_weight = self.kl_beta, self.kl_weight
        total = reconstruction + kl_weight * kl + self.weight_decay * l2
        return VAELoss(total, reconstruction, kl, l2, kl_beta, kl_weight)

    # ------------------------------------------------------------------
    # Numpy interface (eval mode, no gradient).
    # ------------------------------------------------------------------

    @contextmanager
    def _evaluating(self) -> Iterator[None]:
        """Eval mode and no gradient inside; the previous mode is restored."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.train(was_training)

    def _as_input(self, x: npt.ArrayLike | torch.Tensor) -> torch.Tensor:
        reference = self.encoder_hidden.weight
        if isinstance(x, torch.Tensor):
            tensor = x.detach().to(device=reference.device, dtype=reference.dtype)
        else:
            # `torch.tensor` copies, so a read-only array is accepted quietly.
            tensor = torch.tensor(
                np.asarray(x), dtype=reference.dtype, device=reference.device
            )
        if tensor.ndim != 2 or tensor.shape[1] != self.n_features:
            raise ValueError(
                f"x must be 2-D with {self.n_features} columns; got shape "
                f"{tuple(tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("x holds NaN or infinite values")
        return tensor

    def latents(self, x: npt.ArrayLike | torch.Tensor) -> npt.NDArray[Any]:
        """Representation ``mu`` of each row (eval mode).

        Args:
            x: Matrix ``(n, n_features)``: a numpy array, a pandas frame or a
                tensor.

        Returns:
            Array ``(n, d)`` in the model's dtype (float32).
        """
        with self._evaluating():
            mu, _ = self.encode(self._as_input(x))
            result: npt.NDArray[Any] = mu.cpu().numpy()
            return result

    def reconstruct(self, x: npt.ArrayLike | torch.Tensor) -> npt.NDArray[Any]:
        """Reconstruction of each row from ``mu`` (eval mode), ``(n, n_features)``."""
        with self._evaluating():
            x_hat = self(self._as_input(x)).x_hat
            result: npt.NDArray[Any] = x_hat.cpu().numpy()
            return result

    def reconstruction_error(self, x: npt.ArrayLike | torch.Tensor) -> float:
        """Mean squared error of the reconstruction from ``mu``, no penalty.

        The quantity that early stopping and the hyperparameter search
        minimize on validation rows: averaged over the rows and the
        ``n_features`` proteins, like the pathway autoencoder's.
        Deterministic, and it draws nothing from the global generator.
        """
        with self._evaluating():
            tensor = self._as_input(x)
            x_hat = self(tensor).x_hat
            return float((x_hat - tensor).square().mean().item())

    def diagnostics(self, x: npt.ArrayLike | torch.Tensor) -> VAEDiagnostics:
        """Collapsed latent dimensions and dead hidden units on ``x``.

        Args:
            x: At least two rows, typically the training fold.

        Raises:
            ValueError: If ``x`` has fewer than two rows.
        """
        with self._evaluating():
            tensor = self._as_input(x)
            if tensor.shape[0] < 2:
                raise ValueError("diagnostics need at least two rows")
            hidden = self._activate(self.encoder_hidden(tensor))
            mu, logvar = self.encode(tensor)
            hidden_decoder = self._activate(self.decoder_hidden(mu))
            kl = self.kl_terms(mu, logvar).mean(dim=0)
            # On the CPU before float64: the MPS backend has no float64.
            dead_encoder = (hidden == 0).all(dim=0).cpu().double().mean()
            dead_decoder = (hidden_decoder == 0).all(dim=0).cpu().double().mean()
            return VAEDiagnostics(
                mu_variance=mu.cpu().double().var(dim=0, unbiased=False).numpy(),
                kl_per_dimension=kl.cpu().double().numpy(),
                dead_hidden_encoder=float(dead_encoder.item()),
                dead_hidden_decoder=float(dead_decoder.item()),
            )

    def extra_repr(self) -> str:
        """Summary shown by ``repr``."""
        return (
            f"n_features={self.n_features}, hidden_dim={self.hidden_dim}, "
            f"latent_dim={self.latent_dim}, beta={self.beta}, "
            f"kl_warmup_epochs={self.kl_warmup_epochs}, dropout={self.dropout}, "
            f"weight_decay={self.weight_decay}, "
            f"hidden_activation={self.hidden_activation}"
        )
