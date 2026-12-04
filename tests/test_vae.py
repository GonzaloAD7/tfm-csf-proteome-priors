"""Tests of the variational autoencoder (ADR-0022).

Synthetic data only. One test builds the model at its real size (7,005
inputs) with synthetic inputs.
"""

from __future__ import annotations

import copy
import math
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import distributions
from torch.nn import functional

from tfm.models.vae import (
    HIDDEN_ACTIVATIONS,
    LOGVAR_MAX,
    OBSERVATION_VARIANCE,
    VAE,
    VAEDiagnostics,
    VAELoss,
    kl_warmup_beta,
)
from tfm.utils.io import project_root

_MODEL_CONFIG = project_root() / "configs" / "model" / "vae.yaml"
_P, _H, _D = 30, 16, 4

# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


def _data(n: int, p: int = _P, *, seed: int = 0, rank: int = 3) -> torch.Tensor:
    """Low-rank structure plus noise, z-scored by column like a fold matrix."""
    gen = torch.Generator().manual_seed(seed)
    factors = torch.randn(n, rank, generator=gen, dtype=torch.float64)
    loadings = torch.randn(rank, p, generator=gen, dtype=torch.float64)
    noise = torch.randn(n, p, generator=gen, dtype=torch.float64)
    x = factors @ loadings + 0.5 * noise
    return ((x - x.mean(dim=0)) / x.std(dim=0)).float()


def _model(seed: int = 0, **kwargs: Any) -> VAE:
    settings: dict[str, Any] = {"latent_dim": _D, "hidden_dim": _H}
    settings.update(kwargs)
    return VAE(_P, generator=torch.Generator().manual_seed(seed), **settings)


def _train(
    model: VAE,
    x: torch.Tensor,
    n_epochs: int,
    *,
    lr: float = 1e-2,
    batch_size: int = 16,
    seed: int = 0,
) -> list[float]:
    """Minimal epoch loop, not the project's training loop; returns the losses."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    order_gen = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for epoch in range(n_epochs):
        model.set_epoch(epoch)
        order = torch.randperm(x.shape[0], generator=order_gen)
        for start in range(0, x.shape[0], batch_size):
            optimizer.zero_grad()
            loss = model.loss(x[order[start : start + batch_size]]).total
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
    model.set_epoch(None)
    return losses


# -----------------------------------------------------------------------------
# Core tests.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("activation", HIDDEN_ACTIVATIONS)
@pytest.mark.parametrize("latent_dim", [2, 4])
@pytest.mark.parametrize("training", [True, False])
def test_vae_forward_shape(activation: str, latent_dim: int, training: bool) -> None:
    model = _model(latent_dim=latent_dim, hidden_activation=activation, dropout=0.2)
    model.train(training)
    x = _data(12)

    out = model(x)
    assert out.x_hat.shape == (12, _P)
    assert out.mu.shape == out.logvar.shape == out.z.shape == (12, latent_dim)
    assert bool((out.logvar <= LOGVAR_MAX).all())
    if not training:
        assert torch.equal(out.z, out.mu)
    mu, logvar = model.encode(x)
    assert mu.shape == logvar.shape == (12, latent_dim)
    assert model.decode(mu).shape == (12, _P)

    loss = model.loss(x)
    assert isinstance(loss, VAELoss)
    for part in (loss.total, loss.reconstruction, loss.kl, loss.l2):
        assert part.ndim == 0

    # Numpy interface: arrays, frames and tensors; mu as the representation.
    array = x.numpy()
    latents = model.latents(array)
    assert latents.shape == (12, latent_dim) and latents.dtype == np.float32
    assert model.n_latent == latent_dim
    frame = pd.DataFrame(array, columns=[f"p{j}" for j in range(_P)])
    assert np.array_equal(model.latents(frame), latents)
    assert np.array_equal(model.latents(x), latents)
    assert model.reconstruct(array).shape == (12, _P)
    assert model.training is training

    with pytest.raises(ValueError, match="columns"):
        model(x[:, :-1])
    with pytest.raises(ValueError, match="columns"):
        model.latents(array[:, :-1])


def test_vae_no_nan() -> None:
    """Finite losses, weights and outputs in the hard corners of the search.

    The top of the learning-rate range, the largest dropout and beta = 1;
    extreme inputs; and a log-variance driven far up (the cap holds it) or
    far down (exp underflows to 0 without NaN).
    """
    x = _data(48, seed=1)
    torch.manual_seed(1)
    model = _model(seed=1, beta=1.0, dropout=0.3, kl_warmup_epochs=10)
    losses = _train(model, x, 60, lr=1e-2, batch_size=16, seed=1)
    assert all(math.isfinite(value) for value in losses)
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
    assert np.isfinite(model.latents(x)).all()
    assert math.isfinite(model.reconstruction_error(x))
    diagnostics = model.diagnostics(x)
    assert np.isfinite(diagnostics.mu_variance).all()
    assert np.isfinite(diagnostics.kl_per_dimension).all()

    # Extreme but finite inputs, in both modes, with gradients.
    big = 1e4 * _data(8, seed=2)
    for training in (True, False):
        model.train(training)
        model.zero_grad()
        out = model(big)
        assert bool((out.logvar <= LOGVAR_MAX).all())
        loss = model.loss(big)
        assert math.isfinite(float(loss.total.item()))
        loss.total.backward()
        assert all(
            p.grad is not None and bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
        )

    # A log-variance pushed to +-1000 before the cap.
    for bias, capped in ((1e3, True), (-1e3, False)):
        extreme = copy.deepcopy(model)
        with torch.no_grad():
            extreme.logvar_head.weight.zero_()
            extreme.logvar_head.bias.fill_(bias)
        extreme.train()
        extreme.zero_grad()
        out = extreme(x)
        expected = LOGVAR_MAX if capped else bias
        assert bool((out.logvar == expected).all())
        loss = extreme.loss(x)
        assert math.isfinite(float(loss.total.item()))
        loss.total.backward()
        assert all(
            p.grad is not None and bool(torch.isfinite(p.grad).all())
            for p in extreme.parameters()
        )

    # Non-finite input is refused, not propagated.
    bad = x.numpy().copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.latents(bad)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN"):
        model.reconstruction_error(bad)


def test_kl_warmup_schedule() -> None:
    """beta_t = beta * min(1, epoch / 50), epochs from 0; the loss follows it."""
    assert kl_warmup_beta(0, 1.0, 50) == 0.0
    assert kl_warmup_beta(1, 1.0, 50) == pytest.approx(0.02)
    assert kl_warmup_beta(25, 1.0, 50) == pytest.approx(0.5)
    assert kl_warmup_beta(49, 1.0, 50) == pytest.approx(0.98)
    assert kl_warmup_beta(50, 1.0, 50) == 1.0
    assert kl_warmup_beta(199, 1.0, 50) == 1.0
    assert kl_warmup_beta(None, 1.0, 50) == 1.0
    assert kl_warmup_beta(10, 0.1, 50) == pytest.approx(0.02)
    assert kl_warmup_beta(0, 0.1, 0) == 0.1
    schedule = [kl_warmup_beta(epoch, 0.1, 50) for epoch in range(120)]
    assert all(b >= a for a, b in zip(schedule, schedule[1:], strict=False))
    assert schedule[0] == 0.0 and set(schedule[50:]) == {0.1}
    for epoch in (-1, 1.5, True):
        with pytest.raises(ValueError, match="epoch"):
            kl_warmup_beta(epoch, 1.0, 50)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup_epochs"):
        kl_warmup_beta(3, 1.0, -1)
    for beta in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="beta"):
            kl_warmup_beta(3, beta, 50)

    # The model applies it through set_epoch; eval mode makes the loss exact.
    beta, weight_decay = 0.4, 1e-3
    model = _model(seed=3, beta=beta, weight_decay=weight_decay).eval()
    assert model.epoch is None and model.kl_beta == beta
    x = _data(20, seed=3)
    for epoch, expected_beta in ((0, 0.0), (25, beta / 2), (50, beta), (None, beta)):
        model.set_epoch(epoch)
        assert model.epoch == epoch
        loss = model.loss(x)
        assert loss.kl_beta == pytest.approx(expected_beta)
        assert loss.kl_weight == pytest.approx(
            2 * OBSERVATION_VARIANCE * expected_beta / _P
        )
        expected = (
            loss.reconstruction + loss.kl_weight * loss.kl + weight_decay * loss.l2
        )
        torch.testing.assert_close(loss.total, expected, rtol=0, atol=0)
    model.set_epoch(0)
    loss = model.loss(x)
    torch.testing.assert_close(
        loss.total, loss.reconstruction + weight_decay * loss.l2, rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="epoch"):
        model.set_epoch(-2)
    assert model.epoch == 0
    # The epoch is a state of the loop, not of the model's weights.
    assert "epoch" not in "".join(model.state_dict())


# -----------------------------------------------------------------------------
# Further checks.
# -----------------------------------------------------------------------------


def test_loss_is_the_scaled_negative_elbo() -> None:
    """(p / 2) * (total - wd * l2) = -ELBO (unit-variance Gaussian) - const.

    Checked in float64 against ``torch.distributions``, in eval mode (``z =
    mu``) and in training mode (one draw of ``z``); the weight decay adds
    ``2 * wd * w`` to the gradient of the weights and nothing to the biases.
    """
    beta, weight_decay = 0.7, 1e-2
    model = _model(seed=4, beta=beta, weight_decay=weight_decay).double()
    # Non-zero biases, so that a penalty on them would show.
    with torch.no_grad():
        bias_gen = torch.Generator().manual_seed(4)
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.copy_(0.1 * torch.randn(param.shape, generator=bias_gen))
    x = _data(25, seed=4).double()

    def negative_elbo(
        out_x_hat: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        likelihood = distributions.Normal(out_x_hat, math.sqrt(OBSERVATION_VARIANCE))
        posterior = distributions.Normal(mu, torch.exp(0.5 * logvar))
        prior = distributions.Normal(torch.zeros_like(mu), torch.ones_like(mu))
        log_lik = likelihood.log_prob(x).sum(dim=-1)
        kl = distributions.kl_divergence(posterior, prior).sum(dim=-1)
        return (-log_lik + beta * kl).mean()

    constant = 0.5 * _P * math.log(2 * math.pi)
    model.eval()
    out = model(x)
    loss = model.loss(x)
    torch.testing.assert_close(
        loss.reconstruction, (out.x_hat - x).square().mean(), rtol=1e-12, atol=0
    )
    torch.testing.assert_close(
        0.5 * _P * (loss.total - weight_decay * loss.l2),
        negative_elbo(out.x_hat, out.mu, out.logvar) - constant,
        rtol=1e-12,
        atol=1e-10,
    )
    squares = sum(
        param.square().sum()
        for name, param in model.named_parameters()
        if name.endswith("weight")
    )
    assert isinstance(squares, torch.Tensor)
    torch.testing.assert_close(loss.l2, squares, rtol=1e-12, atol=0)

    # Training mode: the same identity for the drawn z (dropout 0 draws nothing).
    model.train()
    torch.manual_seed(11)
    loss = model.loss(x)
    torch.manual_seed(11)
    mu, logvar = model.encode(x)
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
    x_hat = model.decode(z)
    torch.testing.assert_close(
        0.5 * _P * (loss.total - weight_decay * loss.l2),
        negative_elbo(x_hat, mu, logvar) - constant,
        rtol=1e-12,
        atol=1e-10,
    )

    # Weight decay in the gradient.
    plain = copy.deepcopy(model)
    plain.weight_decay = 0.0
    model.eval()
    plain.eval()
    model.zero_grad()
    plain.zero_grad()
    model.loss(x).total.backward()
    plain.loss(x).total.backward()
    for (name, param), (_, other) in zip(
        model.named_parameters(), plain.named_parameters(), strict=True
    ):
        assert param.grad is not None and other.grad is not None
        expected = 2 * weight_decay * param.detach() if name.endswith("weight") else 0
        torch.testing.assert_close(
            param.grad - other.grad,
            torch.as_tensor(expected, dtype=torch.float64).expand_as(param),
            rtol=1e-10,
            atol=1e-12,
        )


def test_evaluation_is_deterministic_and_uses_mu() -> None:
    """latents/reconstruct/error: eval mode, no draw, previous mode restored."""
    model = _model(seed=5, dropout=0.3)
    model.train()
    x = _data(30, seed=5)

    state = torch.get_rng_state()
    latents = model.latents(x)
    reconstruction = model.reconstruct(x)
    error = model.reconstruction_error(x)
    diagnostics = model.diagnostics(x)
    assert torch.equal(torch.get_rng_state(), state)
    assert model.training
    assert np.array_equal(model.latents(x), latents)
    assert model.reconstruction_error(x) == error

    model.eval()
    with torch.no_grad():
        mu, logvar = model.encode(x)
        x_hat = model.decode(mu)
        loss = model.loss(x)
    assert np.array_equal(latents, mu.numpy())
    assert np.array_equal(reconstruction, x_hat.numpy())
    assert error == pytest.approx(float(((x_hat - x) ** 2).mean()), rel=1e-6)
    assert error == pytest.approx(float(loss.reconstruction), rel=1e-6)

    assert isinstance(diagnostics, VAEDiagnostics)
    assert np.allclose(diagnostics.mu_variance, latents.astype(np.float64).var(axis=0))
    assert diagnostics.kl_per_dimension.shape == (_D,)
    assert diagnostics.kl_per_dimension.sum() == pytest.approx(float(loss.kl), rel=1e-5)
    assert 0.0 <= diagnostics.dead_hidden_encoder <= 1.0

    # Training mode draws: two passes differ and the generator moves.
    model.train()
    state = torch.get_rng_state()
    first, second = model(x), model(x)
    assert not torch.equal(first.x_hat, second.x_hat)
    assert not torch.equal(torch.get_rng_state(), state)

    # The error is on the per-entry scale: a decoder that outputs 0 gives mean(x^2).
    with torch.no_grad():
        model.decoder_output.weight.zero_()
        model.decoder_output.bias.zero_()
    assert model.reconstruction_error(x) == pytest.approx(
        float((x**2).mean()), rel=1e-6
    )


def test_dropout_acts_on_the_hidden_layers_in_training_only() -> None:
    x = _data(20, seed=6)
    for rate in (0.0, 0.5):
        model = _model(seed=6, dropout=rate)
        assert model.encoder_dropout.p == model.decoder_dropout.p == rate
        # Posterior variance 0, so z = mu also in training mode.
        with torch.no_grad():
            model.logvar_head.weight.zero_()
            model.logvar_head.bias.fill_(-1e3)
        model.eval()
        reference = model(x)
        model.train()
        torch.manual_seed(6)
        trained = model(x)
        assert torch.equal(trained.z, trained.mu)
        if rate == 0.0:
            assert torch.equal(trained.x_hat, reference.x_hat)
        else:
            # Dropout changes mu (encoder) and the reconstruction (decoder).
            assert not torch.equal(trained.mu, reference.mu)
            assert not torch.equal(model.decode(reference.mu), reference.x_hat)

    # Where it acts: on the outputs of the two hidden layers, never on the
    # input or the latent code. ELU is 0 only at 0, so a zero entry fed to the
    # next layer is a dropped unit, and the kept ones are scaled by 1 / (1 - p).
    model = _model(seed=6, dropout=0.5, hidden_activation="elu")
    seen: dict[str, torch.Tensor] = {}

    def keep(name: str) -> Any:
        def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            del module
            seen[name] = inputs[0].detach().clone()

        return hook

    for name in ("encoder_hidden", "mu_head", "decoder_hidden", "decoder_output"):
        getattr(model, name).register_forward_pre_hook(keep(name))
    model.train()
    out = model(x)
    assert torch.equal(seen["encoder_hidden"], x)
    assert torch.equal(seen["decoder_hidden"], out.z)
    with torch.no_grad():
        encoder_hidden = functional.elu(model.encoder_hidden(x))
        decoder_hidden = functional.elu(model.decoder_hidden(out.z))
    for name, hidden in (
        ("mu_head", encoder_hidden),
        ("decoder_output", decoder_hidden),
    ):
        fed = seen[name]
        dropped = fed == 0
        assert 0.3 < float(dropped.double().mean()) < 0.7
        torch.testing.assert_close(fed[~dropped], 2 * hidden[~dropped])


def test_reparameterization() -> None:
    model = _model(seed=7)
    mu = torch.tensor([[0.5, -1.0, 2.0, 0.0]]).expand(40_000, _D).clone()
    logvar = torch.tensor([[0.0, -2.0, 1.0, -6.0]]).expand(40_000, _D).clone()
    model.eval()
    assert torch.equal(model.reparameterize(mu, logvar), mu)
    model.train()
    torch.manual_seed(7)
    z = model.reparameterize(mu, logvar)
    torch.testing.assert_close(z.mean(dim=0), mu[0], rtol=0, atol=0.05)
    torch.testing.assert_close(
        z.std(dim=0), torch.exp(0.5 * logvar[0]), rtol=0.03, atol=0
    )

    # Gradients reach mu and logvar through the draw.
    mu_leaf = mu[:3].clone().requires_grad_(True)
    logvar_leaf = logvar[:3].clone().requires_grad_(True)
    torch.manual_seed(8)
    model.reparameterize(mu_leaf, logvar_leaf).sum().backward()
    torch.manual_seed(8)
    eps = torch.randn_like(mu_leaf)
    assert mu_leaf.grad is not None and logvar_leaf.grad is not None
    torch.testing.assert_close(mu_leaf.grad, torch.ones_like(mu_leaf))
    torch.testing.assert_close(
        logvar_leaf.grad, 0.5 * torch.exp(0.5 * logvar_leaf.detach()) * eps
    )


def test_training_reduces_error_and_is_deterministic() -> None:
    x = _data(64, seed=8)

    def run(seed: int) -> tuple[VAE, list[float]]:
        torch.manual_seed(seed)
        model = _model(seed=seed, dropout=0.1, weight_decay=1e-4, kl_warmup_epochs=5)
        losses = _train(model, x, 40, lr=5e-3, seed=seed)
        return model, losses

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        initial = _model(seed=8).reconstruction_error(x)
        first, losses = run(8)
        second, _ = run(8)
        other, _ = run(9)
    finally:
        torch.use_deterministic_algorithms(previous)
    assert first.reconstruction_error(x) < 0.7 * initial
    assert np.mean(losses[-8:]) < np.mean(losses[:8])
    for key, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[key])
    assert not torch.equal(first.mu_head.weight, other.mu_head.weight)
    assert first.epoch is None


def test_initialization_rules() -> None:
    """Xavier uniform weights, zero biases, one generator per layer."""
    model = VAE(
        300, latent_dim=8, hidden_dim=64, generator=torch.Generator().manual_seed(9)
    )
    for layer in model._layers():
        fan_out, fan_in = layer.weight.shape
        bound = math.sqrt(6 / (fan_in + fan_out))
        assert float(layer.weight.detach().abs().max()) <= bound
        assert torch.equal(layer.bias, torch.zeros_like(layer.bias))
    big = model.encoder_hidden.weight
    assert float(big.detach().std()) == pytest.approx(
        math.sqrt(2 / (300 + 64)), rel=0.03
    )

    # A layer's start depends on the seed and its own shape only.
    other_d = VAE(
        300, latent_dim=16, hidden_dim=64, generator=torch.Generator().manual_seed(9)
    )
    assert torch.equal(model.encoder_hidden.weight, other_d.encoder_hidden.weight)
    assert torch.equal(model.decoder_output.weight, other_d.decoder_output.weight)
    same = VAE(
        300, latent_dim=8, hidden_dim=64, generator=torch.Generator().manual_seed(9)
    )
    for a, b in zip(model.parameters(), same.parameters(), strict=True):
        assert torch.equal(a, b)
    different = VAE(
        300, latent_dim=8, hidden_dim=64, generator=torch.Generator().manual_seed(10)
    )
    assert not torch.equal(model.mu_head.weight, different.mu_head.weight)
    # reset_parameters with the same generator gives the constructor's draw.
    with torch.no_grad():
        for param in different.parameters():
            param.add_(1.0)
    different.reset_parameters(torch.Generator().manual_seed(9))
    for a, b in zip(model.parameters(), different.parameters(), strict=True):
        assert torch.equal(a, b)

    # With the global generator, building a model takes exactly five draws.
    torch.manual_seed(3)
    VAE(_P, latent_dim=_D, hidden_dim=_H)
    after_model = torch.rand(1)
    torch.manual_seed(3)
    torch.randint(0, 2**63 - 1, (5,))
    assert torch.equal(after_model, torch.rand(1))
    # With an explicit generator, none.
    state = torch.get_rng_state()
    VAE(_P, latent_dim=_D, hidden_dim=_H, generator=torch.Generator().manual_seed(3))
    assert torch.equal(torch.get_rng_state(), state)


def test_parameter_counts_and_real_size() -> None:
    """About 3.6 million parameters, ~27x the autoencoder's."""
    model = _model()
    encoder = (_P * _H + _H) + 2 * (_H * _D + _D)
    decoder = (_D * _H + _H) + (_H * _P + _P)
    assert model.parameter_counts() == {
        "encoder": encoder,
        "decoder": decoder,
        "total": encoder + decoder,
    }
    assert model.n_parameters == sum(p.numel() for p in model.parameters())
    assert "latent_dim=4" in repr(model) and "hidden_activation=relu" in repr(model)

    expected = {16: 3_606_397, 32: 3_618_717, 64: 3_643_357}
    for latent_dim, count in expected.items():
        real = VAE(
            7005, latent_dim=latent_dim, generator=torch.Generator().manual_seed(0)
        )
        assert real.n_parameters == count
    # Pathway autoencoder: 132,865 effective parameters (expert mask, d_u = 16).
    assert 3.6e6 <= expected[32] <= 3.65e6
    assert expected[32] / 132_865 == pytest.approx(27.2, abs=0.05)

    # One training step at the real size on synthetic inputs.
    torch.manual_seed(0)
    x = torch.randn(64, 7005)
    real.train()
    loss = real.loss(x)
    loss.total.backward()
    assert math.isfinite(float(loss.total.item()))
    assert real.latents(x[:5]).shape == (5, 64)


def test_config_matches_design() -> None:
    """`configs/model/vae.yaml`: the architecture and the search space."""
    cfg = OmegaConf.load(_MODEL_CONFIG)
    assert cfg.name == "vae"
    assert cfg.hidden_dim == 256
    assert cfg.kl_warmup_epochs == 50
    assert cfg.hidden_activation in HIDDEN_ACTIVATIONS
    assert (cfg.max_epochs, cfg.early_stopping_patience) == (200, 20)
    assert cfg.validation_fraction == 0.15
    assert cfg.batch_size in (32, 64)
    assert cfg.n_trials == 20
    space = OmegaConf.to_container(cfg.search_space)
    assert space == {
        "latent_dim": {"type": "categorical", "choices": [16, 32, 64]},
        "beta": {"type": "categorical", "choices": [0.1, 1.0]},
        "dropout": {"type": "uniform", "low": 0.0, "high": 0.3},
        "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
        "weight_decay": {"type": "loguniform", "low": 1e-8, "high": 1e-3},
    }
    assert isinstance(space, dict)
    # The defaults are points of the search space.
    for key in ("dropout", "lr", "weight_decay"):
        assert space[key]["low"] <= cfg[key] <= space[key]["high"]
    for key in ("latent_dim", "beta"):
        assert cfg[key] in space[key]["choices"]

    model = VAE.from_config(cfg, _P)
    assert (model.hidden_dim, model.latent_dim, model.beta) == (256, 32, 1.0)
    assert (model.kl_warmup_epochs, model.dropout) == (50, cfg.dropout)
    assert model.weight_decay == cfg.weight_decay
    tuned = VAE.from_config(
        cfg, _P, latent_dim=16, beta=0.1, dropout=0.25, weight_decay=3e-7
    )
    assert (tuned.latent_dim, tuned.beta, tuned.dropout) == (16, 0.1, 0.25)
    assert tuned.weight_decay == 3e-7 and tuned.encoder_dropout.p == 0.25
    seeded = VAE.from_config(cfg, _P, generator=torch.Generator().manual_seed(1))
    direct = VAE(_P, latent_dim=32, generator=torch.Generator().manual_seed(1))
    assert torch.equal(seeded.encoder_hidden.weight, direct.encoder_hidden.weight)

    # The Hydra override `model=vae` composes with the base config.
    with initialize_config_dir(
        version_base=None, config_dir=str(project_root() / "configs")
    ):
        composed = compose(config_name="base", overrides=["model=vae"])
    assert composed.model.name == "vae"
    assert composed.model.search_space == cfg.search_space


_BAD_ARGUMENTS: list[tuple[dict[str, Any], str]] = [
    ({"n_features": 0}, "n_features"),
    ({"latent_dim": 0}, "latent_dim"),
    ({"latent_dim": 2.0}, "latent_dim"),
    ({"latent_dim": True}, "latent_dim"),
    ({"hidden_dim": -1}, "hidden_dim"),
    ({"beta": -0.1}, "beta"),
    ({"beta": math.nan}, "beta"),
    ({"kl_warmup_epochs": -1}, "warmup_epochs"),
    ({"kl_warmup_epochs": 2.5}, "warmup_epochs"),
    ({"dropout": 1.0}, "dropout"),
    ({"dropout": -0.1}, "dropout"),
    ({"weight_decay": -1e-3}, "weight_decay"),
    ({"weight_decay": math.inf}, "weight_decay"),
    ({"hidden_activation": "tanh"}, "hidden_activation"),
]


@pytest.mark.parametrize(("kwargs", "message"), _BAD_ARGUMENTS)
def test_bad_arguments_raise(kwargs: dict[str, Any], message: str) -> None:
    settings: dict[str, Any] = {"n_features": _P, "latent_dim": _D, "hidden_dim": _H}
    settings.update(kwargs)
    n_features = settings.pop("n_features")
    with pytest.raises(ValueError, match=message):
        VAE(n_features, **settings)


def test_bad_inputs_raise() -> None:
    model = _model()
    with pytest.raises(ValueError, match="2-D"):
        model.latents(np.zeros(_P))
    with pytest.raises(ValueError, match="two rows"):
        model.diagnostics(np.zeros((1, _P)))


def test_diagnostics_count_dead_hidden_units() -> None:
    x = _data(30, seed=12)
    for activation, expected in (("relu", (3 / _H, 2 / _H)), ("elu", (0.0, 0.0))):
        model = _model(seed=12, hidden_activation=activation)
        with torch.no_grad():
            model.encoder_hidden.bias[:3] = -1e3
            model.decoder_hidden.bias[:2] = -1e3
            # No other unit is dead: large positive biases elsewhere, and
            # mu = 0 so that the decoder's pre-activations are its biases.
            model.encoder_hidden.bias[3:] = 1e3
            model.decoder_hidden.bias[2:] = 1e3
            model.mu_head.weight.zero_()
            model.mu_head.bias.zero_()
        diagnostics = model.diagnostics(x)
        assert (diagnostics.dead_hidden_encoder, diagnostics.dead_hidden_decoder) == (
            pytest.approx(expected[0]),
            pytest.approx(expected[1]),
        )
    # A collapsed dimension: mu constant over the rows, posterior = prior.
    model = _model(seed=12)
    with torch.no_grad():
        model.mu_head.weight[0].zero_()
        model.logvar_head.weight[0].zero_()
        model.logvar_head.bias[0] = 0.0
    diagnostics = model.diagnostics(x)
    assert diagnostics.mu_variance[0] == 0.0
    assert diagnostics.kl_per_dimension[0] == pytest.approx(0.0, abs=1e-12)
    assert (diagnostics.mu_variance[1:] > 0).all()


def test_state_dict_copies_and_dtype() -> None:
    model = _model(seed=13, dropout=0.2)
    model.set_epoch(7)
    names = set(model.state_dict())
    assert names == {
        f"{layer}.{kind}"
        for layer in (
            "encoder_hidden",
            "mu_head",
            "logvar_head",
            "decoder_hidden",
            "decoder_output",
        )
        for kind in ("weight", "bias")
    }
    x = _data(10, seed=13)
    fresh = _model(seed=99, dropout=0.2)
    fresh.load_state_dict(model.state_dict())
    assert np.array_equal(fresh.latents(x), model.latents(x))
    assert fresh.epoch is None
    for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert np.array_equal(clone.latents(x), model.latents(x))
        assert clone.epoch == 7
    double = copy.deepcopy(model).double()
    assert double.latents(x).dtype == np.float64
