"""Tests of the representation training loops.

Synthetic data only: small pathway autoencoders and VAEs on random matrices,
so the whole file runs in seconds and needs no data file.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from tfm.models.pathway_ae import PathwayAutoencoder
from tfm.models.vae import VAE
from tfm.training.representations import (
    BATCH_SIZES,
    CONVERGENCE_MAX_EPOCHS,
    CONVERGENCE_TOL,
    CONVERGENCE_WINDOW,
    MAX_EPOCHS,
    PATIENCE,
    VALIDATION_FRACTION,
    ConvergenceSettings,
    EarlyStoppingSettings,
    check_device,
    convergence_reached,
    early_stopping_split,
    first_converged_epoch,
    init_generator,
    monitor_start,
    relative_change,
    seed_streams,
    train_representation,
    train_to_convergence,
    validation_size,
)
from tfm.utils.io import project_root

_CONFIGS = project_root() / "configs" / "model"
_BASE_SEED = 42
_N_FEATURES = 40
_N_UNASSIGNED = 9
_N_NODES = 6

# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


def _cohort(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Standardized low-rank inputs (float32) and event flags."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 4)) @ rng.standard_normal((4, _N_FEATURES))
    x += rng.standard_normal((n, _N_FEATURES))
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    events = rng.random(n) < 0.45
    return x.astype(np.float32), events


def _mask(seed: int = 0) -> np.ndarray:
    """Mask over the last 31 proteins; the first 9 are the dense block."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((_N_FEATURES, _N_NODES), dtype=bool)
    assigned = np.arange(_N_UNASSIGNED, _N_FEATURES)
    for node in range(_N_NODES):
        mask[rng.choice(assigned, size=7, replace=False), node] = True
    for row in assigned:
        if not mask[row].any():
            mask[row, rng.integers(_N_NODES)] = True
    return mask


def _pae(seed: int = 0, mask_seed: int = 0) -> PathwayAutoencoder:
    return PathwayAutoencoder(
        _mask(mask_seed),
        np.arange(_N_UNASSIGNED),
        d_u=3,
        l1_lambda=1e-4,
        l2_lambda=1e-5,
        generator=init_generator(seed),
    )


def _vae(seed: int = 0, warmup: int = 5) -> VAE:
    return VAE(
        _N_FEATURES,
        latent_dim=4,
        hidden_dim=16,
        dropout=0.1,
        weight_decay=1e-5,
        kl_warmup_epochs=warmup,
        generator=init_generator(seed),
    )


_BUILDERS: dict[str, Callable[[int], torch.nn.Module]] = {
    "pathway_ae": lambda seed: _pae(seed),
    "vae": lambda seed: _vae(seed),
}

_SETTINGS = EarlyStoppingSettings(lr=1e-2, batch_size=16, max_epochs=60, patience=8)


def _fit(model: torch.nn.Module, x: Any, events: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("fold_key", (1, 0, None))
    kwargs.setdefault("seed", 0)
    kwargs.setdefault("base_seed", _BASE_SEED)
    kwargs.setdefault("settings", _SETTINGS)
    return train_representation(model, x, events, **kwargs)


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    wa, wb = _weights(a), _weights(b)
    return wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


# -----------------------------------------------------------------------------
# Core tests.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(_BUILDERS))
def test_no_test_in_representation_fit(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only training rows reach the model; the held-out 15% never gets a step.

    Every tensor the model's ``loss`` and ``reconstruction_error`` receive is
    recorded and its rows matched against the cohort: gradient passes see
    exactly the fitted rows, validation passes exactly the held-out rows, and
    no row of the test fold ever appears. Changing the held-out rows leaves the
    training trajectory unchanged.
    """
    x_all, events_all = _cohort(100, seed=1)
    order = np.random.default_rng(5).permutation(100)
    train, test = np.sort(order[:70]), np.sort(order[70:])
    x_train, events_train = x_all[train], events_all[train]
    lookup = {row.tobytes(): i for i, row in enumerate(x_all)}

    model = _BUILDERS[kind](0)
    grad_rows: list[set[int]] = []
    eval_rows: set[int] = set()
    original_loss = model.loss

    def recording_loss(x: torch.Tensor) -> Any:
        rows = {lookup[r.tobytes()] for r in x.detach().cpu().numpy()}
        if torch.is_grad_enabled():
            grad_rows.append(rows)
        else:
            eval_rows.update(rows)
        return original_loss(x)

    original_error = model.reconstruction_error

    def recording_error(x: Any) -> float:
        rows = np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x)
        eval_rows.update(lookup[r.tobytes()] for r in rows.astype(np.float32))
        return original_error(x)

    monkeypatch.setattr(model, "loss", recording_loss)
    monkeypatch.setattr(model, "reconstruction_error", recording_error)
    fit = _fit(model, x_train, events_train)

    fitted = set(train[fit.fit_index].tolist())
    held_out = set(train[fit.val_index].tolist())
    assert fitted.isdisjoint(held_out) and fitted | held_out == set(train.tolist())
    assert grad_rows and set().union(*grad_rows) == fitted
    # Every epoch sees every fitted row once.
    per_epoch = math.ceil(fit.n_fit / _SETTINGS.batch_size)
    assert len(grad_rows) == fit.n_epochs * per_epoch == fit.n_steps
    # Validation sees the held-out rows; the final latent variance is computed
    # on the fitted rows. Nothing else, and never a test row.
    assert held_out <= eval_rows <= held_out | fitted
    seen = eval_rows | set().union(*grad_rows)
    assert seen.isdisjoint(test.tolist())

    # The held-out rows only steer the stopping: change them and the training
    # loss of every common epoch is the same, bit for bit.
    altered = x_train.copy()
    altered[fit.val_index] = np.random.default_rng(9).standard_normal(
        (fit.n_val, _N_FEATURES)
    )
    refit = _fit(_BUILDERS[kind](0), altered, events_train)
    np.testing.assert_array_equal(refit.val_index, fit.val_index)
    common = min(refit.n_epochs, fit.n_epochs)
    np.testing.assert_array_equal(refit.train_loss[:common], fit.train_loss[:common])


def test_early_stop_split_fixed_per_fold() -> None:
    """The split depends on the fold, never on the seed, the mask or the model."""
    x, events = _cohort(120, seed=2)
    key = (1, 0, None)
    expected = early_stopping_split(events, key, base_seed=_BASE_SEED)
    fits = [
        _fit(_pae(seed=0), x, events, seed=0),
        _fit(_pae(seed=1), x, events, seed=1),
        _fit(_pae(seed=0, mask_seed=7), x, events, seed=2),  # another mask
        _fit(_vae(seed=3), x, events, seed=3),
    ]
    for fit in fits:
        np.testing.assert_array_equal(fit.fit_index, expected[0])
        np.testing.assert_array_equal(fit.val_index, expected[1])
    # The seeds did change the fits.
    assert not np.array_equal(fits[0].train_loss, fits[1].train_loss)
    # The proteome does not enter the split: shuffled values, same rows.
    shuffled = np.random.default_rng(0).permutation(x.ravel()).reshape(x.shape)
    np.testing.assert_array_equal(_fit(_pae(), shuffled, events).val_index, expected[1])
    # Repeated calls agree.
    again = early_stopping_split(events, key, base_seed=_BASE_SEED)
    np.testing.assert_array_equal(again[1], expected[1])

    # Every fold has its own split, and the global seed is part of it.
    keys = [(1, 0, None), (1, 0, 0), (1, 0, 1), (1, 0, 2), (1, 1, None), (2, 0, None)]
    splits = [
        tuple(early_stopping_split(events, k, base_seed=_BASE_SEED)[1]) for k in keys
    ]
    assert len(set(splits)) == len(keys)
    other_seed = early_stopping_split(events, key, base_seed=_BASE_SEED + 1)[1]
    assert not np.array_equal(other_seed, expected[1])


def test_convergence_stopping_rule() -> None:
    """Stop at the first epoch whose relative change over the window is < tol."""
    # A hand-solved case: L_e = 1 + 2^-e, window 5, tol 1e-3. The change at
    # epoch e is 2^-(e-5) (31/32) / (1 + 2^-(e-5)): 1.89e-3 at e = 14 and
    # 9.45e-4 at e = 15, so the first epoch is 15 (17 if epochs < 12 are not
    # monitored, as during a warm-up).
    losses = [1.0 + 2.0**-e for e in range(40)]
    assert first_converged_epoch(losses, tol=1e-3, window=5) == 15
    assert first_converged_epoch(losses, tol=1e-3, window=5, start=12) == 17
    assert relative_change(losses[:15], 5) > 1e-3 > relative_change(losses[:16], 5)
    # Strictly below: a change equal to tol does not stop.
    assert not convergence_reached([1.0, 0.5], tol=0.5, window=1)
    assert convergence_reached([1.0, 0.5], tol=0.5000001, window=1)
    # Not before `window` epochs, zero and non-finite losses.
    assert first_converged_epoch([2.0] * 10, tol=1e-12, window=4) == 4
    assert math.isnan(relative_change([1.0, 1.0], 2))
    assert convergence_reached([0.0, 0.0], tol=1e-5, window=1)
    assert relative_change([0.0, 1.0], 1) == math.inf
    assert not convergence_reached([math.nan, 1.0], tol=1.0, window=1)
    # A geometric decay keeps a constant relative change: never converges.
    assert (
        first_converged_epoch([0.9**e for e in range(500)], tol=1e-5, window=50) is None
    )

    # The loop stops at exactly that epoch and returns the objective there.
    x, _ = _cohort(80, seed=3)
    model = _pae()
    settings = ConvergenceSettings(
        lr=1e-2, batch_size=16, tol=1e-4, window=10, max_epochs=3000
    )
    fit = train_to_convergence(model, x, seed=0, settings=settings)
    assert fit.converged and not fit.diverged
    assert fit.n_epochs == len(fit.losses)
    assert first_converged_epoch(fit.losses, tol=1e-4, window=10) == fit.n_epochs - 1
    assert fit.relative_change < 1e-4
    assert fit.final_loss == fit.losses[-1]
    with torch.no_grad():
        recomputed = model.loss(torch.from_numpy(x))
    assert fit.final_loss == float(recomputed.total.item())
    assert fit.final_reconstruction == model.reconstruction_error(x)
    assert fit.n_steps == fit.n_epochs * math.ceil(80 / 16)
    assert model.max_abs_outside_mask() == 0.0

    # The cap: a tolerance of 0 is never met.
    capped = train_to_convergence(
        _pae(),
        x,
        seed=0,
        settings=ConvergenceSettings(lr=1e-2, batch_size=16, tol=0.0, max_epochs=12),
    )
    assert (capped.n_epochs, capped.converged) == (12, False)
    assert len(capped.losses) == 12

    # With a KL warm-up both compared epochs must be past it: warm-up 5 and
    # window 3 give epoch 8 at the earliest, even with a huge tolerance.
    vae = _vae(warmup=5)
    early = train_to_convergence(
        vae,
        x,
        seed=0,
        settings=ConvergenceSettings(lr=1e-3, batch_size=16, tol=10.0, window=3),
    )
    assert early.converged and early.n_epochs - 1 == 5 + 3
    assert early.monitor_from == 5 and vae.epoch is None and not vae.training


# -----------------------------------------------------------------------------
# The split.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "n_val"), [(271, 41), (272, 41), (180, 27), (181, 28), (182, 28), (10, 2)]
)
def test_early_stopping_split_sizes_and_strata(n: int, n_val: int) -> None:
    """ceil(0.15 n) rows, allocated to the event strata by largest remainder."""
    assert validation_size(n, VALIDATION_FRACTION) == n_val
    rng = np.random.default_rng(n)
    events = rng.random(n) < 0.5
    fit_index, val_index = early_stopping_split(
        events.astype(int), (3, 2, 1), base_seed=7
    )
    assert val_index.size == n_val and fit_index.size == n - n_val
    assert np.array_equal(np.sort(np.concatenate([fit_index, val_index])), np.arange(n))
    assert np.all(np.diff(val_index) > 0) and np.all(np.diff(fit_index) > 0)
    assert fit_index.dtype == val_index.dtype == np.int64
    expected_events = n_val * events.sum() / n
    assert abs(events[val_index].sum() - expected_events) < 1
    # The same events as booleans or 0/1 give the same split.
    as_bool = early_stopping_split(events, (3, 2, 1), base_seed=7)[1]
    np.testing.assert_array_equal(as_bool, val_index)


def test_early_stopping_split_edge_cases() -> None:
    """One stratum, two rows, and bad inputs."""
    only_censored = np.zeros(20, dtype=bool)
    _, val = early_stopping_split(only_censored, (1, 0, None), base_seed=0)
    assert val.size == 3
    fit, val = early_stopping_split([True, False], (1, 0, None), base_seed=0)
    assert fit.size == val.size == 1
    assert validation_size(2, 0.99) == 1
    with pytest.raises(ValueError, match="0/1"):
        early_stopping_split([0, 2, 1], (1, 0, None), base_seed=0)
    with pytest.raises(ValueError, match="1-D"):
        early_stopping_split(np.zeros((4, 2)), (1, 0, None), base_seed=0)
    with pytest.raises(ValueError, match="n must be"):
        early_stopping_split([True], (1, 0, None), base_seed=0)
    with pytest.raises(ValueError, match="validation_fraction"):
        early_stopping_split([True, False], (1, 0, None), base_seed=0, fraction=1.0)
    for key in [(0, 0, None), (1, -1, None), (1, 0, -1), (1, 0)]:
        with pytest.raises(ValueError, match="fold_key"):
            early_stopping_split([True, False], key, base_seed=0)
    with pytest.raises(ValueError, match="base_seed"):
        early_stopping_split([True, False], (1, 0, None), base_seed=-1)


# -----------------------------------------------------------------------------
# Early stopping.
# -----------------------------------------------------------------------------


def test_early_stopping_keeps_best_epoch() -> None:
    """The model ends with the weights of its best epoch; patience counts."""
    x, events = _cohort(90, seed=4)
    model = _pae()
    settings = EarlyStoppingSettings(lr=1e-2, batch_size=16, max_epochs=400, patience=8)
    fit = _fit(model, x, events, settings=settings)
    assert fit.stopped_early and not fit.diverged
    assert fit.n_epochs == fit.best_epoch + settings.patience + 1
    assert fit.best_val_error == fit.val_error.min() == fit.val_error[fit.best_epoch]
    # No epoch after the best one improved on it.
    assert np.all(fit.val_error[fit.best_epoch + 1 :] >= fit.best_val_error)
    assert model.reconstruction_error(x[fit.val_index]) == fit.best_val_error
    assert len(fit.train_loss) == len(fit.val_error) == fit.n_epochs
    assert fit.n_steps == fit.n_epochs * math.ceil(fit.n_fit / settings.batch_size)
    assert fit.monitor_from == 0 and not model.training
    assert model.max_abs_outside_mask() == 0.0
    # Latent variance over the fitted rows, with the final weights.
    latents = model.latents(x[fit.fit_index]).astype(np.float64)
    np.testing.assert_allclose(fit.latent_variance, latents.var(axis=0))
    assert fit.latent_variance.shape == (model.n_latent,)
    assert fit.summary()["n_val"] == fit.n_val == validation_size(90, 0.15)

    # Without a stop, the cap.
    capped = _fit(
        _pae(),
        x,
        events,
        settings=EarlyStoppingSettings(lr=1e-3, batch_size=32, max_epochs=5),
    )
    assert (capped.n_epochs, capped.stopped_early) == (5, False)


def test_vae_warmup_is_not_monitored(monkeypatch: pytest.MonkeyPatch) -> None:
    """VAE: set_epoch every epoch; best epoch and patience only after warm-up."""
    x, events = _cohort(90, seed=6)
    warmup = 12
    model = _vae(warmup=warmup)
    assert monitor_start(model) == warmup and monitor_start(_pae()) == 0
    calls: list[int | None] = []
    original = model.set_epoch

    def recording(epoch: int | None) -> None:
        calls.append(epoch)
        original(epoch)

    monkeypatch.setattr(model, "set_epoch", recording)
    settings = EarlyStoppingSettings(lr=1e-2, batch_size=16, max_epochs=60, patience=3)
    fit = _fit(model, x, events, settings=settings)
    assert calls == [*range(fit.n_epochs), None]
    assert fit.monitor_from == warmup
    assert fit.best_epoch >= warmup
    assert fit.n_epochs >= warmup + settings.patience
    assert model.epoch is None and not model.training
    # Even if the warm-up held the lowest error, it is not selected.
    best_monitored = fit.val_error[warmup:].min()
    assert fit.best_val_error == best_monitored
    with pytest.raises(ValueError, match="warm-up"):
        _fit(
            _vae(warmup=10),
            x,
            events,
            settings=EarlyStoppingSettings(lr=1e-3, batch_size=16, max_epochs=10),
        )


# -----------------------------------------------------------------------------
# Seeds and determinism.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(_BUILDERS))
def test_training_is_deterministic_and_isolated(kind: str) -> None:
    """Same seed, same weights; the caller's random state is left untouched."""
    x, events = _cohort(80, seed=8)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    first = _BUILDERS[kind](0)
    fit_a = _fit(first, x, events, seed=4)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.are_deterministic_algorithms_enabled() == deterministic

    # Another global state before the call changes nothing.
    torch.manual_seed(999)
    torch.rand(17)
    second = _BUILDERS[kind](0)
    fit_b = _fit(second, x, events, seed=4)
    assert _same_weights(first, second)
    np.testing.assert_array_equal(fit_a.train_loss, fit_b.train_loss)
    np.testing.assert_array_equal(fit_a.val_error, fit_b.val_error)

    # Another seed: other batch order (and VAE noise), same split.
    third = _BUILDERS[kind](0)
    fit_c = _fit(third, x, events, seed=5)
    assert not _same_weights(first, third)
    np.testing.assert_array_equal(fit_c.val_index, fit_a.val_index)

    # Convergence fits are deterministic too.
    settings = ConvergenceSettings(lr=1e-3, batch_size=16, max_epochs=8)
    conv_a = train_to_convergence(_BUILDERS[kind](1), x, seed=2, settings=settings)
    conv_b = train_to_convergence(_BUILDERS[kind](1), x, seed=2, settings=settings)
    np.testing.assert_array_equal(conv_a.losses, conv_b.losses)


def test_seed_streams_and_init_generator() -> None:
    """Three independent streams per seed; the init stream builds the model."""
    streams = [seed_streams(s) for s in range(20)]
    values = [v for s in streams for v in s]
    assert len(set(values)) == len(values)
    assert all(0 <= v < 2**63 for v in values)
    assert seed_streams(3) == seed_streams(3)
    assert torch.equal(
        init_generator(3).get_state(),
        torch.Generator().manual_seed(seed_streams(3).init).get_state(),
    )
    # One seed, two masks: the dense block starts identically.
    a, b = _pae(seed=2, mask_seed=0), _pae(seed=2, mask_seed=7)
    assert torch.equal(a.dense_encoder.weight, b.dense_encoder.weight)
    assert not torch.equal(_pae(seed=3).dense_encoder.weight, a.dense_encoder.weight)
    with pytest.raises(ValueError, match="seed"):
        seed_streams(-1)


def test_dataframe_and_tensor_inputs_agree() -> None:
    """A pandas frame (as fold_matrices returns) and a tensor give one fit."""
    x, events = _cohort(70, seed=10)
    frame = pd.DataFrame(x, index=pd.Index(range(1000, 1070), name="RID"))
    fit_frame = _fit(first := _pae(), frame, pd.Series(events).to_numpy())
    fit_tensor = _fit(second := _pae(), torch.from_numpy(x), events)
    assert _same_weights(first, second)
    np.testing.assert_array_equal(fit_frame.val_error, fit_tensor.val_error)


# -----------------------------------------------------------------------------
# Divergence, settings and bad arguments.
# -----------------------------------------------------------------------------


class _Exploding(PathwayAutoencoder):
    """A pathway autoencoder whose training loss turns NaN after some steps."""

    def __init__(self, after: int) -> None:
        super().__init__(
            _mask(),
            np.arange(_N_UNASSIGNED),
            d_u=3,
            generator=init_generator(0),
        )
        self.after = after
        self.calls = 0

    def loss(self, x: torch.Tensor) -> Any:
        terms = super().loss(x)
        if torch.is_grad_enabled():
            self.calls += 1
            if self.calls > self.after:
                return terms._replace(total=terms.total * math.nan)
        return terms


def test_divergence_is_reported() -> None:
    """A NaN loss stops the fit and the last good weights are restored."""
    x, events = _cohort(80, seed=11)
    steps_per_epoch = math.ceil(68 / 16)  # 80 rows, 12 held out
    model = _Exploding(after=10 * steps_per_epoch + 2)
    fit = _fit(model, x, events)
    assert fit.diverged and not fit.stopped_early
    assert fit.n_epochs == 11 and len(fit.val_error) == 10
    # The NaN batch is never stepped on, nor anything after it.
    assert fit.n_steps == 10 * steps_per_epoch + 2
    assert fit.best_epoch == int(np.argmin(fit.val_error))
    assert model.reconstruction_error(x[fit.val_index]) == fit.best_val_error
    assert all(torch.isfinite(p).all() for p in model.parameters())

    # Diverging before any monitored epoch: the initial weights come back.
    first = _Exploding(after=2)
    initial = _weights(first)
    early = _fit(first, x, events)
    assert early.diverged and early.best_epoch == -1
    assert early.best_val_error == math.inf
    assert all(torch.equal(initial[k], v) for k, v in _weights(first).items())

    conv = train_to_convergence(
        _Exploding(after=3),
        x,
        seed=0,
        settings=ConvergenceSettings(lr=1e-3, batch_size=16),
    )
    assert conv.diverged and not conv.converged and math.isnan(conv.final_loss)


def test_settings_from_config() -> None:
    """The model configs hold the design's values; the tuned values override."""
    pae_cfg = OmegaConf.load(_CONFIGS / "pathway_ae.yaml")
    vae_cfg = OmegaConf.load(_CONFIGS / "vae.yaml")
    for cfg in (pae_cfg, vae_cfg):
        settings = EarlyStoppingSettings.from_config(cfg)
        assert settings.batch_size in BATCH_SIZES
        assert (settings.max_epochs, settings.patience) == (MAX_EPOCHS, PATIENCE)
        assert settings.validation_fraction == VALIDATION_FRACTION
        assert settings.lr == cfg.lr
    tuned = EarlyStoppingSettings.from_config(pae_cfg, lr=3e-4, batch_size=32)
    assert (tuned.lr, tuned.batch_size) == (3e-4, 32)

    conv = ConvergenceSettings.from_config(pae_cfg, lr=2e-3, batch_size=32)
    assert (conv.tol, conv.window, conv.max_epochs) == (
        CONVERGENCE_TOL,
        CONVERGENCE_WINDOW,
        CONVERGENCE_MAX_EPOCHS,
    )
    assert (conv.lr, conv.batch_size) == (2e-3, 32)
    assert (CONVERGENCE_TOL, CONVERGENCE_WINDOW, CONVERGENCE_MAX_EPOCHS) == (
        1e-5,
        50,
        2000,
    )
    with pytest.raises(ValueError, match="convergence"):
        ConvergenceSettings.from_config(vae_cfg)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"lr": 0.0, "batch_size": 32}, "lr"),
        ({"lr": math.nan, "batch_size": 32}, "lr"),
        ({"lr": 1e-3, "batch_size": 0}, "batch_size"),
        ({"lr": 1e-3, "batch_size": 32.0}, "batch_size"),
        ({"lr": 1e-3, "batch_size": 32, "max_epochs": 0}, "max_epochs"),
        ({"lr": 1e-3, "batch_size": 32, "patience": 0}, "patience"),
        ({"lr": 1e-3, "batch_size": 32, "validation_fraction": 0.0}, "fraction"),
    ],
)
def test_bad_settings_raise(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EarlyStoppingSettings(**kwargs)


def test_bad_arguments_raise() -> None:
    x, events = _cohort(40, seed=12)
    with pytest.raises(ValueError, match="one entry per row"):
        _fit(_pae(), x, events[:-1])
    with pytest.raises(ValueError, match="NaN"):
        bad = x.copy()
        bad[3, 4] = np.nan
        _fit(_pae(), bad, events)
    with pytest.raises(ValueError, match="2-D"):
        _fit(_pae(), x[0], events[:1])
    with pytest.raises(ValueError, match="seed"):
        _fit(_pae(), x, events, seed=-1)
    with pytest.raises(ValueError, match="fold_key"):
        _fit(_pae(), x, events, fold_key=(1, 0))
    with pytest.raises(TypeError, match="lacks"):
        _fit(torch.nn.Linear(3, 2), x, events)
    with pytest.raises(TypeError, match="torch module"):
        _fit(object(), x, events)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tol"):
        ConvergenceSettings(lr=1e-3, batch_size=8, tol=-1.0)
    with pytest.raises(ValueError, match="window"):
        ConvergenceSettings(lr=1e-3, batch_size=8, window=0)


# -----------------------------------------------------------------------------
# Devices. The `mps` tests run only on Apple silicon and skip elsewhere.
# -----------------------------------------------------------------------------

_needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available (Apple silicon)"
)


def test_check_device() -> None:
    """The loops train on the CPU or MPS and refuse any other device."""
    assert check_device("cpu") == torch.device("cpu")
    assert check_device(torch.device("mps")).type == "mps"
    for device in ("cuda", "meta"):
        with pytest.raises(ValueError, match="support the devices"):
            check_device(device)


def test_fits_report_device() -> None:
    """Both loops record the device they trained on."""
    x, events = _cohort(60)
    fit = _fit(
        _pae(),
        x,
        events,
        settings=EarlyStoppingSettings(lr=1e-2, batch_size=16, max_epochs=3),
    )
    conv = train_to_convergence(
        _vae(warmup=1),
        x,
        seed=0,
        settings=ConvergenceSettings(lr=1e-2, batch_size=16, max_epochs=3),
    )
    assert fit.device == "cpu" and fit.summary()["device"] == "cpu"
    assert conv.device == "cpu" and conv.summary()["device"] == "cpu"


@_needs_mps
@pytest.mark.parametrize("name", sorted(_BUILDERS))
def test_mps_fits_deterministic_and_isolated(name: str) -> None:
    """On an Apple-silicon GPU (MPS) two fits with one seed are bit-identical.

    Early stopping and convergence, both models: same weights and errors in
    the two fits, the global MPS generator (the VAE's noise there) left as it
    was, the model still on the GPU, and its numpy methods usable.
    """
    x, events = _cohort(80)
    early = EarlyStoppingSettings(lr=1e-2, batch_size=16, max_epochs=12, patience=4)
    converge = ConvergenceSettings(lr=1e-2, batch_size=16, max_epochs=8)
    states: list[dict[str, torch.Tensor]] = []
    curves: list[np.ndarray] = []
    model: Any = None
    for _ in range(2):
        torch.mps.manual_seed(123)
        before = torch.mps.get_rng_state()
        model = _BUILDERS[name](0).to("mps")
        fit = _fit(model, x, events, settings=early)
        conv = train_to_convergence(model, x, seed=1, settings=converge)
        assert torch.equal(before, torch.mps.get_rng_state())
        assert fit.device == conv.device == "mps"
        assert not fit.diverged and not conv.diverged
        assert next(model.parameters()).device.type == "mps"
        states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        curves.append(np.concatenate([fit.val_error, conv.losses]))
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    np.testing.assert_array_equal(curves[0], curves[1])
    latents = model.latents(x)
    assert isinstance(latents, np.ndarray) and np.isfinite(latents).all()
    if isinstance(model, PathwayAutoencoder):
        assert model.max_abs_outside_mask() == 0.0
    else:
        assert np.isfinite(model.diagnostics(x).mu_variance).all()


# -----------------------------------------------------------------------------
# The timing script, on a tiny synthetic project.
# -----------------------------------------------------------------------------


def _load_timing_script(monkeypatch: pytest.MonkeyPatch) -> Any:
    import importlib.util
    import sys

    path = project_root() / "scripts" / "05c_representation_timing.py"
    spec = importlib.util.spec_from_file_location("representation_timing", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_timing_script_reads_masks_only(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timing script runs on synthetic data and reads only the mask files."""
    from scipy import sparse

    from tfm.data.masks import save_mask_npz, sha256_file

    masks_dir = tmp_path / "data" / "processed" / "masks"
    masks_dir.mkdir(parents=True)
    sha = save_mask_npz(masks_dir / "expert_tau1.npz", _mask())
    np.save(masks_dir / "unassigned_rows.npy", np.arange(_N_UNASSIGNED))
    pd.DataFrame(
        {
            "file": ["expert_tau1.npz", "unassigned_rows.npy"],
            "sha256": [sha, sha256_file(masks_dir / "unassigned_rows.npy")],
        }
    ).to_csv(masks_dir / "manifest.csv", index=False)

    pae_cfg = OmegaConf.load(_CONFIGS / "pathway_ae.yaml")
    pae_cfg.d_u = 3
    pae_cfg.max_epochs = 6
    pae_cfg.convergence.max_epochs = 5
    vae_cfg = OmegaConf.load(_CONFIGS / "vae.yaml")
    vae_cfg.hidden_dim, vae_cfg.latent_dim = 8, 3
    vae_cfg.kl_warmup_epochs, vae_cfg.max_epochs = 2, 6
    timing = OmegaConf.load(project_root() / "configs" / "representation_timing.yaml")
    block = timing.representation_timing
    block.masks_dir = str(masks_dir)
    block.synthetic.n_features = _N_FEATURES
    block.sizes = {"outer": 40, "inner": 30}
    block.n_jobs = 1
    block.log = str(tmp_path / "reports" / "logs" / "representation_timing.txt")
    block.table = str(tmp_path / "reports" / "tables" / "representation_timing.csv")
    cfg = OmegaConf.create({"seed": _BASE_SEED, "model": pae_cfg, "vae_model": vae_cfg})
    cfg.representation_timing = block

    reads: list[str] = []

    def spy(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(path: Any, *args: Any, **kwargs: Any) -> Any:
            reads.append(str(path))
            return original(path, *args, **kwargs)

        return wrapper

    script = _load_timing_script(monkeypatch)
    monkeypatch.setattr(pd, "read_csv", spy(pd.read_csv))
    monkeypatch.setattr(pd, "read_parquet", spy(pd.read_parquet))
    monkeypatch.setattr(np, "load", spy(np.load))
    monkeypatch.setattr(sparse, "load_npz", spy(sparse.load_npz))
    monkeypatch.setattr(script.sp, "load_npz", spy(script.sp.load_npz))
    table, medians, budget = script.run_timing(cfg)

    assert reads and all(
        str(masks_dir) in r for r in reads
    ), "a file outside the masks folder was read"
    assert len(table) == 2 + 3 * 2 * 2 + 3 * 2 * 2
    assert (table["max_abs_outside_mask"].dropna() == 0.0).all()
    assert set(table["loop"]) == {"early_stopping", "convergence"}
    assert (table.loc[table["loop"] == "convergence", "n_epochs"] == 5).all()
    assert set(medians["size"]) == {"outer", "inner"}
    assert set(budget["block"]) >= {"pae_final_outer", "stability_convergence"}
    log = (tmp_path / "reports" / "logs" / "representation_timing.txt").read_text(
        encoding="utf-8"
    )
    assert "synthetic" in log and sha in log
    assert "device: cpu" in log
    for name in ("pathway_ae", "vae"):
        assert (
            f"determinism {name}: 3 epochs on cpu: identical weights and losses "
            "in 2 fits True; global generator restored True" in log
        )

    # A mask that does not match its manifest is refused.
    np.save(masks_dir / "unassigned_rows.npy", np.arange(_N_UNASSIGNED + 1))
    with pytest.raises(ValueError, match="sha256"):
        script.run_timing(cfg)
