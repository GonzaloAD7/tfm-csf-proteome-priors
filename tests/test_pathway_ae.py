"""Tests of the pathway autoencoder (ADR-0022).

Synthetic data only. Two tests build the model on the real expert mask and on
one permuted mask (``data/processed/masks/``: pathway metadata, no patient
data) and auto-skip when those files are absent, so the suite runs on a fresh
clone.
"""

from __future__ import annotations

import copy
import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from scipy import sparse
from sksurv.linear_model import CoxPHSurvivalAnalysis

from tfm.evaluation.metrics import make_structured_target
from tfm.models.layers import MaskedLinear, xavier_bounds_by_node
from tfm.models.pathway_ae import (
    ACTIVATIONS,
    DECODER_NORMALIZATION,
    MaskedEncoder,
    NonNegativeMaskedEncoder,
    PathwayAELoss,
    PathwayAutoencoder,
    SparseMaskedLayer,
    UnitNormMaskedDecoder,
    connection_index,
    inverse_softplus,
)
from tfm.utils.io import project_root

_MASKS_DIR = project_root() / "data" / "processed" / "masks"
_MODEL_CONFIG = project_root() / "configs" / "model" / "pathway_ae.yaml"

# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


class _Layout:
    """A small mask with the three groups of proteins interleaved."""

    def __init__(
        self,
        n_features: int = 40,
        n_unassigned: int = 9,
        n_nodes: int = 6,
        n_dropped: int = 0,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_features)
        self.unassigned = np.sort(order[:n_unassigned])
        self.dropped = np.sort(order[n_unassigned : n_unassigned + n_dropped])
        self.assigned = np.sort(order[n_unassigned + n_dropped :])
        mask = np.zeros((n_features, n_nodes), dtype=bool)
        for node in range(n_nodes):
            size = int(rng.integers(3, 9))
            mask[rng.choice(self.assigned, size=size, replace=False), node] = True
        for row in self.assigned:  # every assigned protein is in some node
            if not mask[row].any():
                mask[row, rng.integers(n_nodes)] = True
        self.mask = mask
        self.n_features = n_features
        self.n_nodes = n_nodes

    @property
    def assigned_mask(self) -> torch.Tensor:
        return torch.from_numpy(self.mask[self.assigned])


def _data(n: int, n_features: int, seed: int = 0) -> torch.Tensor:
    """Correlated, column-standardized inputs (float64)."""
    gen = torch.Generator().manual_seed(seed)
    factors = torch.randn(n, 4, generator=gen, dtype=torch.float64)
    loadings = torch.randn(4, n_features, generator=gen, dtype=torch.float64)
    noise = torch.randn(n, n_features, generator=gen, dtype=torch.float64)
    x = factors @ loadings + noise
    return (x - x.mean(dim=0)) / x.std(dim=0)


def _model(
    layout: _Layout, seed: int = 0, double: bool = True, **kwargs: object
) -> PathwayAutoencoder:
    kwargs.setdefault("d_u", 3)
    model = PathwayAutoencoder(
        layout.mask,
        layout.unassigned,
        generator=torch.Generator().manual_seed(seed),
        **kwargs,  # type: ignore[arg-type]
    )
    return model.double() if double else model


def _randomize_biases(model: PathwayAutoencoder, seed: int = 0) -> None:
    """Biases start at 0; give them values so that tests see them."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in (model.encoder, model.dense_encoder, model.dense_decoder):
            assert layer.bias is not None
            layer.bias.copy_(torch.randn(layer.bias.shape, generator=gen))
        model.decoder.bias.copy_(torch.randn(model.decoder.bias.shape, generator=gen))


def _train(model: PathwayAutoencoder, x: torch.Tensor, steps: int) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model.loss(x).total
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def _as_matrix(layer: SparseMaskedLayer, values: torch.Tensor) -> torch.Tensor:
    """One value per connection (e.g. a gradient), as a proteins x nodes matrix."""
    matrix = values.new_zeros(layer.n_rows * layer.n_nodes)
    matrix[layer.connection_index] = values
    return matrix.view(layer.n_rows, layer.n_nodes)


def _reference_loss(model: PathwayAutoencoder, x: torch.Tensor) -> PathwayAELoss:
    """The loss written from the definitions of ADR-0022, on dense matrices."""
    mask = model.mask.to(x.dtype)
    enc = model.encoder
    assert enc.bias is not None
    assert model.dense_encoder.bias is not None
    assert model.dense_decoder.bias is not None
    raw = enc.parameter_matrix()
    if model.non_negative_encoder:
        raw = torch.nn.functional.softplus(raw)
    w_e = raw * mask
    v_d = model.decoder.parameter_matrix() * mask
    w_d = v_d / torch.linalg.vector_norm(v_d, dim=0, keepdim=True)
    x_a = x[:, model.assigned_index]
    x_u = x[:, model.unassigned_index]
    z = x_a @ w_e + enc.bias
    u = x_u @ model.dense_encoder.weight + model.dense_encoder.bias
    if model.activation == "relu":
        z, u = torch.relu(z), torch.relu(u)
    x_hat_a = z @ w_d.T + model.decoder.bias
    x_hat_u = u @ model.dense_decoder.weight + model.dense_decoder.bias
    sse_a = ((x_hat_a - x_a) ** 2).sum()
    sse_u = ((x_hat_u - x_u) ** 2).sum()
    n = x.shape[0]
    n_proteins = model.n_assigned + model.n_unassigned
    reconstruction = (sse_a + sse_u) / (n * n_proteins)
    l1 = w_e.abs().sum()
    l2 = (w_e**2).sum()
    total = reconstruction + model.l1_lambda * l1 + model.l2_lambda * l2
    return PathwayAELoss(
        total,
        reconstruction,
        l1,
        l2,
        sse_a / (n * model.n_assigned),
        sse_u / (n * model.n_unassigned),
    )


# -----------------------------------------------------------------------------
# Core tests.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_pathway_ae_forward_shape(activation: str) -> None:
    """Shapes of every output, and the forward pass against its definition."""
    layout = _Layout()
    model = _model(layout, d_u=3, activation=activation)
    _randomize_biases(model)
    n_a, n_u, k = len(layout.assigned), len(layout.unassigned), layout.n_nodes
    assert (model.n_features, model.n_nodes, model.d_u) == (40, k, 3)
    assert (model.n_assigned, model.n_unassigned, model.n_dropped) == (n_a, n_u, 0)
    assert model.n_latent == k + 3
    assert model.assigned_index.tolist() == layout.assigned.tolist()
    assert model.unassigned_index.tolist() == layout.unassigned.tolist()
    assert torch.equal(model.mask, layout.assigned_mask)
    assert torch.equal(model.decoder.mask, model.encoder.mask)
    assert model.node_sizes.tolist() == layout.mask.sum(axis=0).tolist()

    x = _data(11, 40)
    out = model(x)
    assert out.x_hat_assigned.shape == (11, n_a)
    assert out.x_hat_unassigned.shape == (11, n_u)
    assert out.z.shape == (11, k)
    assert out.u.shape == (11, 3)
    single = model(x[0])  # a single patient, without the batch dimension
    assert single.z.shape == (k,) and single.x_hat_assigned.shape == (n_a,)
    torch.testing.assert_close(single.z, out.z[0])

    # The forward pass is the model of ADR-0022 item 1.
    mask = layout.assigned_mask.double()
    assert model.encoder.bias is not None
    w_e = model.encoder.parameter_matrix() * mask
    v_d = model.decoder.parameter_matrix() * mask
    w_d = v_d / v_d.norm(dim=0, keepdim=True)
    z = x[:, layout.assigned] @ w_e + model.encoder.bias
    u = model.dense_encoder(x[:, layout.unassigned])
    if activation == "relu":
        z, u = torch.relu(z), torch.relu(u)
        assert bool((out.z >= 0).all()) and bool((out.z == 0).any())
    torch.testing.assert_close(out.z, z)
    torch.testing.assert_close(out.u, u)
    torch.testing.assert_close(out.x_hat_assigned, z @ w_d.T + model.decoder.bias)
    torch.testing.assert_close(out.x_hat_unassigned, model.dense_decoder(u))

    latents = model.latents(x.numpy())
    assert isinstance(latents, np.ndarray)
    assert latents.shape == (11, k + 3)
    np.testing.assert_allclose(latents[:, :k], out.z.detach().numpy())
    np.testing.assert_allclose(latents[:, k:], out.u.detach().numpy())


def test_unassigned_block_semantics() -> None:
    """The dense block: its own proteins, every connection, in every variant."""
    layout = _Layout(seed=1)
    model = _model(layout, seed=1, d_u=4, l1_lambda=0.1, l2_lambda=0.1)
    _randomize_biases(model, seed=1)
    x = _data(7, 40, seed=1)
    base = model(x)

    # u and x_U^ depend on the unassigned proteins only; z and x_A^ on the
    # assigned ones only.
    moved_u = x.clone()
    moved_u[:, layout.unassigned] += 1.0
    out = model(moved_u)
    assert torch.equal(out.z, base.z)
    assert torch.equal(out.x_hat_assigned, base.x_hat_assigned)
    assert not torch.equal(out.u, base.u)
    assert not torch.equal(out.x_hat_unassigned, base.x_hat_unassigned)
    moved_a = x.clone()
    moved_a[:, layout.assigned] += 1.0
    out = model(moved_a)
    assert torch.equal(out.u, base.u)
    assert torch.equal(out.x_hat_unassigned, base.x_hat_unassigned)
    assert not torch.equal(out.z, base.z)

    # The block is dense: every unassigned protein feeds every one of the d_u
    # nodes, and every node reconstructs every unassigned protein.
    n_u = len(layout.unassigned)
    assert model.dense_encoder.n_connections == n_u * 4
    assert model.dense_decoder.n_connections == n_u * 4
    jacobian = torch.autograd.functional.jacobian(lambda v: model.encode(v)[1], x[0])
    assert isinstance(jacobian, torch.Tensor)
    assert jacobian.shape == (4, 40)
    assert bool((jacobian[:, layout.unassigned] != 0).all())
    assert bool((jacobian[:, layout.assigned] == 0).all())

    # It is outside the penalties (and so outside the interpretation, ADR-0022
    # item 6): changing its weights changes neither l1 nor l2.
    before = model.loss(x)
    with torch.no_grad():
        model.dense_encoder.weight.mul_(3.0)
        model.dense_decoder.weight.mul_(3.0)
    after = model.loss(x)
    assert torch.equal(after.l1, before.l1) and torch.equal(after.l2, before.l2)
    assert not torch.equal(after.reconstruction, before.reconstruction)
    torch.testing.assert_close(
        after.reconstruction_assigned, before.reconstruction_assigned
    )

    # The same block in every variant: same proteins and, for one seed, the
    # same starting weights whatever the mask (permuted rows, or a mask that
    # leaves proteins without a node).
    permuted = layout.mask.copy()
    permuted[layout.assigned] = permuted[np.roll(layout.assigned, 5)]
    coexp_like = layout.mask.copy()
    coexp_like[layout.assigned[:4]] = False
    reference = _model(layout, seed=5, d_u=4)
    for other_mask in (permuted, coexp_like):
        other = PathwayAutoencoder(
            other_mask,
            layout.unassigned,
            d_u=4,
            generator=torch.Generator().manual_seed(5),
        ).double()
        assert other.unassigned_index.tolist() == layout.unassigned.tolist()
        assert torch.equal(other.dense_encoder.weight, reference.dense_encoder.weight)
        assert torch.equal(other.dense_decoder.weight, reference.dense_decoder.weight)
        torch.testing.assert_close(other.encode(x)[1], reference.encode(x)[1])
    assert _model(layout, seed=5, d_u=4).mask.shape != other.mask.shape  # 4 dropped

    # d_u sets the size of the block, and the latents put it after z.
    for d_u in (8, 16, 32):
        sized = _model(layout, d_u=d_u)
        assert sized.encode(x)[1].shape == (7, d_u)
        assert sized.latents(x).shape == (7, layout.n_nodes + d_u)

    # The rows may come as indices in any order or as a boolean vector.
    as_bool = np.zeros(40, dtype=bool)
    as_bool[layout.unassigned] = True
    for rows in (layout.unassigned[::-1].copy(), as_bool, layout.unassigned.tolist()):
        same = PathwayAutoencoder(layout.mask, rows, d_u=4)
        assert same.unassigned_index.tolist() == layout.unassigned.tolist()

    # A protein of the block may not be connected to a pathway node.
    bad = layout.mask.copy()
    bad[layout.unassigned[0], 2] = True
    with pytest.raises(ValueError, match="1 protein.* of the dense block"):
        PathwayAutoencoder(bad, layout.unassigned)


@pytest.mark.parametrize("non_negative", [False, True])
def test_decoder_columns_unit_norm(non_negative: bool) -> None:
    """Every column of W_d * M has norm 1, before and after training."""
    layout = _Layout(seed=2)
    model = _model(
        layout,
        seed=2,
        l1_lambda=1e-3,
        l2_lambda=1e-3,
        non_negative_encoder=non_negative,
    )
    mask = layout.assigned_mask
    x = _data(48, 40, seed=2)
    ones = torch.ones(layout.n_nodes, dtype=torch.float64)

    def check() -> None:
        w_d = model.decoder.masked_weight().detach()
        torch.testing.assert_close(w_d.norm(dim=0), ones, rtol=0, atol=1e-12)
        assert bool((w_d[~mask] == 0).all())
        assert bool((w_d[mask] != 0).all())
        v_d = model.decoder.parameter_matrix().detach()
        assert bool((v_d[~mask] == 0).all())
        torch.testing.assert_close(model.decoder.column_norms(), v_d.norm(dim=0))
        torch.testing.assert_close(w_d, v_d / v_d.norm(dim=0, keepdim=True))

    check()
    # The free parameter itself is not normalized.
    assert float((model.decoder.column_norms() - 1.0).abs().max()) > 0.1
    initial = model.decoder.weight.detach().clone()

    # The gradient of each column of V_d is orthogonal to the column: the
    # loss does not depend on its norm (weight reparametrization).
    model.loss(x).total.backward()
    assert model.decoder.weight.grad is not None
    grad = _as_matrix(model.decoder, model.decoder.weight.grad)
    assert bool((grad[mask] != 0).all())
    v_d = model.decoder.parameter_matrix().detach()
    inner = (grad * v_d).sum(dim=0).abs()
    assert float((inner / (grad.norm(dim=0) * v_d.norm(dim=0))).max()) < 1e-12

    losses = _train(model, x, 100)
    assert losses[-1] < losses[0]
    check()
    assert bool((model.decoder.weight.detach() != initial).all())
    assert model.decoder.max_abs_outside_mask() == 0.0

    # The scale ambiguity is gone: rescaling a column of V_d changes nothing,
    # so encoder and decoder can no longer be rescaled against each other.
    before = model(x)
    scales = torch.linspace(0.2, 5.0, layout.n_nodes, dtype=torch.float64)
    with torch.no_grad():
        model.decoder.weight.mul_(scales[model.decoder.connection_node])
    after = model(x)
    torch.testing.assert_close(
        after.x_hat_assigned, before.x_hat_assigned, rtol=0, atol=1e-12
    )
    check()
    # Rescaling the encoder alone does change the reconstruction.
    with torch.no_grad():
        model.encoder.weight.mul_(1.5)
    assert not torch.allclose(model(x).x_hat_assigned, before.x_hat_assigned)


def test_nonnegative_encoder() -> None:
    """W_e = softplus(V_e) * M: non-negative at the start and after training."""
    layout = _Layout(seed=3)
    mask = layout.assigned_mask
    x = _data(48, 40, seed=3)
    model = _model(
        layout, seed=3, l1_lambda=1e-3, l2_lambda=1e-3, non_negative_encoder=True
    )
    plain = _model(layout, seed=3, l1_lambda=1e-3, l2_lambda=1e-3)
    assert isinstance(model.encoder, NonNegativeMaskedEncoder)
    assert not isinstance(plain.encoder, NonNegativeMaskedEncoder)
    assert model.non_negative_encoder and not plain.non_negative_encoder

    def check() -> None:
        w_e = model.encoder.masked_weight().detach()
        raw = model.encoder.parameter_matrix().detach()
        assert bool((w_e >= 0).all())
        assert bool((w_e[mask] > 0).all())
        assert bool((w_e[~mask] == 0).all())
        torch.testing.assert_close(w_e, torch.nn.functional.softplus(raw) * mask)
        assert model.encoder.max_abs_outside_mask() == 0.0
        # Every node is then a non-negative combination of its proteins.
        positive = torch.rand(5, 40, dtype=torch.float64)
        assert model.encoder.bias is not None
        z = model.encode(positive)[0] - model.encoder.bias
        assert bool((z > 0).all())

    check()
    # It starts from the absolute values of the unconstrained encoder's draw
    # (same seed), so both variants start with the same weight magnitudes.
    torch.testing.assert_close(
        model.encoder.masked_weight().detach(),
        plain.encoder.masked_weight().detach().abs(),
        rtol=1e-6,
        atol=0,
    )
    assert bool((model.encoder.weight.detach() < 0).any())  # V_e is free
    # The rest of the model starts exactly as in the primary variant.
    assert torch.equal(model.decoder.weight, plain.decoder.weight)
    assert torch.equal(model.dense_encoder.weight, plain.dense_encoder.weight)

    # The penalties are on W_e (the weights the model applies), not on V_e.
    l1, l2 = model.encoder_penalties()
    w_e = model.encoder.masked_weight().detach()
    torch.testing.assert_close(l1.detach(), w_e.sum())
    torch.testing.assert_close(l2.detach(), (w_e**2).sum())
    torch.testing.assert_close(model.loss(x).total, _reference_loss(model, x).total)

    initial = model.encoder.weight.detach().clone()
    losses = _train(model, x, 100)
    assert losses[-1] < losses[0]
    check()
    assert bool((model.encoder.weight.detach() != initial).all())

    # The start is finite even when a drawn weight is exactly 0.
    tiny = torch.tensor([0.0, 1e-30, 1e-3, 1.0, 50.0], dtype=torch.float32)
    safe = tiny.clamp_min(torch.finfo(torch.float32).tiny)
    raw = inverse_softplus(safe)
    assert bool(torch.isfinite(raw).all())
    torch.testing.assert_close(
        torch.nn.functional.softplus(raw), safe, rtol=1e-5, atol=0
    )


def test_identity_model_is_linear() -> None:
    """With the identity the risk is a linear form of the input:

    eta(x) = x_A' (W_e * M) D_z beta_z + x_U' U_e D_u beta_u + constant.
    """
    layout = _Layout(n_dropped=3, seed=4)
    model = _model(layout, seed=4, d_u=3)
    _randomize_biases(model, seed=4)
    k = layout.n_nodes
    x_train = _data(150, 40, seed=4).numpy()
    x_test = _data(60, 40, seed=5).numpy()

    weight, bias = model.linear_map()
    assert weight.shape == (40, k + 3) and bias.shape == (k + 3,)
    np.testing.assert_allclose(
        x_test @ weight + bias, model.latents(x_test), atol=1e-12
    )

    # Structure of the map: W_e * M, U_e, and zeros everywhere else.
    assigned, unassigned = layout.assigned, layout.unassigned
    w_e = model.encoder.masked_weight().detach().numpy()
    np.testing.assert_array_equal(weight[np.ix_(assigned, range(k))], w_e)
    np.testing.assert_array_equal(
        weight[np.ix_(unassigned, range(k, k + 3))],
        model.dense_encoder.weight.detach().numpy(),
    )
    assert not weight[np.ix_(assigned, range(k, k + 3))].any()
    assert not weight[np.ix_(unassigned, range(k))].any()
    assert not weight[layout.dropped].any()
    assert not weight[:, :k][~layout.mask].any()  # outside the mask: 0

    # A Cox ridge head on the latents standardized on train, as in the arm.
    rng = np.random.default_rng(4)
    latents_train = model.latents(x_train)
    center, scale = latents_train.mean(axis=0), latents_train.std(axis=0)
    signal = (latents_train - center) / scale @ rng.normal(size=k + 3)
    time = rng.exponential(scale=np.exp(-0.5 * signal))
    event = rng.random(150) < 0.6
    cox = CoxPHSurvivalAnalysis(alpha=1.0).fit(
        (latents_train - center) / scale, make_structured_target(event, time)
    )
    beta = cox.coef_
    assert np.abs(beta).min() > 0
    risk = cox.predict((model.latents(x_test) - center) / scale)

    # The same risk as a linear function of the proteins.
    coefficients = weight @ (beta / scale)  # one per input column
    constant = float(((bias - center) / scale) @ beta)
    np.testing.assert_allclose(x_test @ coefficients + constant, risk, atol=1e-10)
    # ... written as that form: pathway part + dense part + constant.
    beta_z, beta_u = beta[:k], beta[k:]
    pathway_part = x_test[:, assigned] @ (w_e @ (beta_z / scale[:k]))
    dense_part = x_test[:, unassigned] @ (
        model.dense_encoder.weight.detach().numpy() @ (beta_u / scale[k:])
    )
    np.testing.assert_allclose(pathway_part + dense_part + constant, risk, atol=1e-10)
    # A protein's coefficient combines only the nodes it belongs to.
    protein = int(assigned[0])
    own = np.flatnonzero(layout.mask[protein])
    np.testing.assert_allclose(
        coefficients[protein],
        (weight[protein, own] * beta[own] / scale[own]).sum(),
        rtol=1e-12,
    )
    assert not coefficients[layout.dropped].any()

    # Superposition holds for the identity and fails for ReLU, whose model
    # has no linear map.
    a, b = x_test[:5], x_test[5:10]
    zero = np.zeros((1, 40))
    np.testing.assert_allclose(
        model.latents(a + b) - model.latents(zero),
        model.latents(a) + model.latents(b) - 2 * model.latents(zero),
        atol=1e-12,
    )
    relu = _model(layout, seed=4, d_u=3, activation="relu")
    gap = relu.latents(a + b) - relu.latents(a) - relu.latents(b) + relu.latents(zero)
    assert np.abs(gap).max() > 1e-3
    with pytest.raises(ValueError, match="linear only with the identity"):
        relu.linear_map()


def test_coexp_mask_drops_uncovered_proteins() -> None:
    """Assigned proteins outside every module leave x_A and the loss."""
    layout = _Layout(n_dropped=5, seed=6)
    model = _model(layout, seed=6, l1_lambda=1e-3, l2_lambda=1e-3)
    _randomize_biases(model, seed=6)
    n_a, n_u = len(layout.assigned), len(layout.unassigned)
    assert n_a + n_u + 5 == 40
    assert model.n_dropped == 5
    assert model.dropped_index.tolist() == layout.dropped.tolist()
    assert model.assigned_index.tolist() == layout.assigned.tolist()
    assert model.encoder.in_features == n_a
    assert model.decoder.out_features == n_a
    assert model.parameter_counts()["decoder"] == int(layout.mask.sum()) + n_a

    x = _data(20, 40, seed=6)
    x_a, x_u = model.split(x)
    assert torch.equal(x_a, x[:, layout.assigned])
    assert torch.equal(x_u, x[:, layout.unassigned])

    # Nothing depends on the dropped columns.
    changed = x.clone()
    changed[:, layout.dropped] = torch.randn(20, 5, dtype=torch.float64) * 100.0
    base, moved = model.loss(x), model.loss(changed)
    assert all(torch.equal(a, b) for a, b in zip(base, moved, strict=True))
    np.testing.assert_array_equal(model.latents(x), model.latents(changed))
    np.testing.assert_array_equal(model.reconstruct(x), model.reconstruct(changed))
    probe = x.clone().requires_grad_(True)
    model.loss(probe).total.backward()
    assert probe.grad is not None
    assert bool((probe.grad[:, layout.dropped] == 0).all())
    assert bool((probe.grad[:, layout.assigned] != 0).all())

    # The loss averages over the reconstructed proteins only.
    out = model(x)
    sse = ((out.x_hat_assigned - x_a) ** 2).sum() + (
        (out.x_hat_unassigned - x_u) ** 2
    ).sum()
    torch.testing.assert_close(base.reconstruction, sse / (20 * (n_a + n_u)))
    reconstruction = model.reconstruct(x)
    assert reconstruction.shape == (20, 40)
    assert np.isnan(reconstruction[:, layout.dropped]).all()
    kept = np.setdiff1d(np.arange(40), layout.dropped)
    assert np.isfinite(reconstruction[:, kept]).all()
    error = np.mean((reconstruction[:, kept] - x.numpy()[:, kept]) ** 2)
    assert model.reconstruction_error(x) == pytest.approx(error, rel=1e-12)

    # The model equals the one built without those columns.
    reduced = PathwayAutoencoder(
        layout.mask[kept],
        np.flatnonzero(np.isin(kept, layout.unassigned)),
        d_u=3,
        l1_lambda=1e-3,
        l2_lambda=1e-3,
        generator=torch.Generator().manual_seed(6),
    ).double()
    reduced.load_state_dict(
        {
            key: value
            for key, value in model.state_dict().items()
            if not key.endswith("_index")
        },
        strict=False,
    )
    assert reduced.n_dropped == 0
    torch.testing.assert_close(reduced.loss(x[:, kept]).total, base.total)

    # With the expert mask nothing is dropped.
    assert _model(_Layout(seed=6)).n_dropped == 0


# -----------------------------------------------------------------------------
# Loss and penalties.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("activation", "non_negative"),
    [("identity", False), ("relu", False), ("identity", True)],
)
def test_loss_matches_definition(activation: str, non_negative: bool) -> None:
    """Value and gradient of the loss against the dense formulas of the ADR."""
    layout = _Layout(n_dropped=2, seed=7)
    model = _model(
        layout,
        seed=7,
        l1_lambda=0.02,
        l2_lambda=0.03,
        activation=activation,
        non_negative_encoder=non_negative,
    )
    _randomize_biases(model, seed=7)
    x = _data(13, 40, seed=7)

    loss = model.loss(x)
    reference = _reference_loss(model, x)
    for got, expected in zip(loss, reference, strict=True):
        torch.testing.assert_close(got, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(
        loss.total, loss.reconstruction + 0.02 * loss.l1 + 0.03 * loss.l2
    )
    n_a, n_u = model.n_assigned, model.n_unassigned
    torch.testing.assert_close(
        loss.reconstruction,
        (n_a * loss.reconstruction_assigned + n_u * loss.reconstruction_unassigned)
        / (n_a + n_u),
    )
    assert model.reconstruction_error(x) == pytest.approx(loss.reconstruction.item())

    # The gathered penalties and the rescaled decoder give the dense gradient.
    params = list(model.parameters())
    grads = torch.autograd.grad(loss.total, params)
    reference_grads = torch.autograd.grad(reference.total, params)
    for got, expected in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-12)

    # Without penalties the loss is the reconstruction error.
    model.l1_lambda = model.l2_lambda = 0.0
    plain = model.loss(x)
    assert torch.equal(plain.total, plain.reconstruction)


def test_penalties_use_the_connections_of_the_current_mask() -> None:
    """The gathered penalties equal the dense ones, also after a mask is loaded."""
    layout = _Layout(seed=8)
    model = _model(layout, seed=8)
    flat, nodes = connection_index(model.mask)
    n_connections = int(layout.mask.sum())
    assert flat.shape == nodes.shape == (n_connections,)
    assert torch.equal(model.encoder.connection_index, flat)
    assert torch.equal(model.decoder.connection_node, nodes)
    # Only the connections are stored, in the row-major order of the mask.
    assert model.encoder.weight.shape == (n_connections,)
    assert torch.equal(
        model.encoder.parameter_matrix()[model.mask], model.encoder.weight
    )
    assert torch.equal(
        model.encoder.parameter_matrix().flatten()[flat], model.encoder.weight
    )
    assert model.encoder.connection_weights().shape == (n_connections,)

    def assert_dense(module: PathwayAutoencoder) -> None:
        w_e = module.encoder.masked_weight().detach()
        l1, l2 = module.encoder_penalties()
        torch.testing.assert_close(l1.detach(), w_e.abs().sum())
        torch.testing.assert_close(l2.detach(), (w_e**2).sum())
        norms = module.decoder.masked_weight().detach().norm(dim=0)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    assert_dense(model)

    # Another mask on the same proteins, with more connections.
    wider = _Layout(seed=8)
    extra = np.argwhere(~wider.mask[wider.assigned])[:7]
    wider.mask[wider.assigned[extra[:, 0]], extra[:, 1]] = True
    source = _model(wider, seed=9)
    _train(source, _data(16, 40, seed=8), 5)
    assert source.encoder.n_connections == n_connections + 7

    # The index buffers are not saved; they follow the mask that is loaded.
    state = source.state_dict()
    assert not any("connection_" in key for key in state)
    assert {"assigned_index", "unassigned_index", "dropped_index"} <= set(state)
    assert {"encoder.mask", "decoder.mask"} <= set(state)
    model.load_state_dict(state)
    assert torch.equal(model.mask, source.mask)
    assert torch.equal(model.decoder.mask, source.decoder.mask)
    assert model.encoder.connection_index.shape == (n_connections + 7,)
    # The connection vectors are resized to the loaded mask.
    assert model.encoder.weight.shape == model.decoder.weight.shape
    assert model.encoder.weight.shape == (n_connections + 7,)
    assert_dense(model)
    x = _data(9, 40, seed=9)
    for got, expected in zip(model.loss(x), source.loss(x), strict=True):
        assert torch.equal(got, expected)

    # Also when a layer is loaded on its own, in a copy, or after pickling.
    fresh = _model(layout, seed=8)
    fresh.encoder.load_state_dict(source.encoder.state_dict())
    fresh.decoder.load_state_dict(source.decoder.state_dict())
    assert torch.equal(fresh.encoder.connection_index, source.encoder.connection_index)
    assert torch.equal(fresh.decoder.connection_node, source.decoder.connection_node)
    assert_dense(fresh)

    clone = copy.deepcopy(_model(layout, seed=8))
    clone.load_state_dict(state)
    assert_dense(clone)
    assert torch.equal(clone.loss(x).total, source.loss(x).total)
    restored = pickle.loads(pickle.dumps(source))
    assert torch.equal(restored.loss(x).total, source.loss(x).total)
    restored.load_state_dict(_model(layout, seed=8).state_dict())
    assert_dense(restored)
    assert restored.encoder.connection_index.shape == (n_connections,)


@pytest.mark.parametrize("variant", ["identity", "relu", "non_negative"])
def test_training_keeps_weights_outside_mask_at_zero(variant: str) -> None:
    """After 100 Adam steps: zeros outside the mask, unit columns, lower loss."""
    layout = _Layout(n_dropped=2, seed=10)
    mask = layout.assigned_mask
    torch.manual_seed(10)
    model = PathwayAutoencoder(
        layout.mask,
        layout.unassigned,
        d_u=3,
        l1_lambda=1e-3,
        l2_lambda=1e-3,
        activation="relu" if variant == "relu" else "identity",
        non_negative_encoder=variant == "non_negative",
    )
    assert model.encoder.weight.dtype == torch.float32
    assert model.max_abs_outside_mask() == 0.0
    initial_encoder = model.encoder.weight.detach().clone()
    initial_decoder = model.decoder.weight.detach().clone()
    x = _data(64, 40, seed=10).float()

    losses = _train(model, x, 100)

    assert losses[-1] < losses[0]
    assert all(math.isfinite(value) for value in losses)
    assert model.max_abs_outside_mask() == 0.0
    for layer in (model.encoder, model.decoder):
        assert bool((layer.parameter_matrix().detach()[~mask] == 0).all())
        assert bool((layer.masked_weight().detach()[~mask] == 0).all())
    assert bool((model.encoder.weight.detach() != initial_encoder).all())
    assert bool((model.decoder.weight.detach() != initial_decoder).any())
    norms = model.decoder.masked_weight().detach().norm(dim=0)
    torch.testing.assert_close(norms, torch.ones_like(norms), rtol=0, atol=1e-5)
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
    # Tampering is detected: a mask entry switched off in place leaves its
    # stored weight outside the mask (decoder), the other layer is intact,
    # and the index refuses to follow a mask the weights no longer fit.
    row = int(model.decoder.connection_row[0])
    node = int(model.decoder.connection_node[0])
    with torch.no_grad():
        model.decoder.mask[row, node] = False
    stored = abs(float(model.decoder.weight.detach()[0]))
    assert stored > 0
    assert model.max_abs_outside_mask() == stored
    assert model.encoder.max_abs_outside_mask() == 0.0
    with pytest.raises(ValueError, match="connections but weight has"):
        model.decoder.refresh_connection_index()
    with torch.no_grad():
        model.encoder.weight = torch.nn.Parameter(model.encoder.weight[:-1].clone())
    assert model.encoder.max_abs_outside_mask() == math.inf


@pytest.mark.parametrize("non_negative", [False, True])
def test_training_is_deterministic(non_negative: bool) -> None:
    """Same seed, same weights bit for bit, with deterministic algorithms on.

    ``set_all_seeds`` turns ``torch.use_deterministic_algorithms`` on in every
    script; the gathers and the ``index_add`` of the model must run under it.
    """
    layout = _Layout(n_dropped=2, seed=20)
    x = _data(40, 40, seed=20).float()

    def run() -> dict[str, torch.Tensor]:
        torch.manual_seed(20)
        model = PathwayAutoencoder(
            layout.mask,
            layout.unassigned,
            d_u=3,
            l1_lambda=1e-3,
            l2_lambda=1e-3,
            non_negative_encoder=non_negative,
        )
        _train(model, x, 30)
        return {key: value.clone() for key, value in model.state_dict().items()}

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        first, second = run(), run()
    finally:
        torch.use_deterministic_algorithms(previous)
    assert all(torch.equal(first[key], second[key]) for key in first)


class _DenseReference(torch.nn.Module):
    """The autoencoder of ADR-0022 on dense masked matrices.

    ``W_e`` and ``V_d`` are full ``(n_assigned, K)`` parameters multiplied by
    the mask, as the layers stored them before ADR-0029; it starts from the
    weights of ``model``.
    """

    def __init__(self, model: PathwayAutoencoder) -> None:
        super().__init__()
        assert model.encoder.bias is not None
        self.register_buffer("mask", model.mask.to(torch.float64))
        self.w_e = torch.nn.Parameter(model.encoder.parameter_matrix().detach().clone())
        self.b_e = torch.nn.Parameter(model.encoder.bias.detach().clone())
        self.v_d = torch.nn.Parameter(model.decoder.parameter_matrix().detach().clone())
        self.b_a = torch.nn.Parameter(model.decoder.bias.detach().clone())
        self.dense_encoder = copy.deepcopy(model.dense_encoder)
        self.dense_decoder = copy.deepcopy(model.dense_decoder)
        self.assigned = model.assigned_index.clone()
        self.unassigned = model.unassigned_index.clone()
        self.l1, self.l2 = model.l1_lambda, model.l2_lambda

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        w_e = self.w_e * self.mask
        v_d = self.v_d * self.mask
        w_d = v_d / v_d.norm(dim=0, keepdim=True)
        x_a, x_u = x[:, self.assigned], x[:, self.unassigned]
        z = x_a @ w_e + self.b_e
        x_hat_a = z @ w_d.T + self.b_a
        x_hat_u = self.dense_decoder(self.dense_encoder(x_u))
        sse = ((x_hat_a - x_a) ** 2).sum() + ((x_hat_u - x_u) ** 2).sum()
        reconstruction = sse / (x.shape[0] * (x_a.shape[1] + x_u.shape[1]))
        return reconstruction + self.l1 * w_e.abs().sum() + self.l2 * (w_e**2).sum()


def test_sparse_parametrization_trains_as_the_dense_layers() -> None:
    """ADR-0029: the same Adam trajectory as the dense masked matrices.

    Only the connections are parameters now. The dense gradient is 0 outside
    the mask and Adam works entry by entry, so in float64 the two
    implementations stay equal to rounding over many steps.
    """
    layout = _Layout(n_dropped=2, seed=21)
    mask = layout.assigned_mask
    model = _model(layout, seed=21, l1_lambda=1e-3, l2_lambda=1e-3)
    _randomize_biases(model, seed=21)
    reference = _DenseReference(model)
    x = _data(96, 40, seed=21)
    torch.testing.assert_close(
        model.loss(x).total, reference.loss(x), rtol=1e-14, atol=0
    )

    opt_sparse = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt_dense = torch.optim.Adam(reference.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(21)
    for _ in range(60):
        batch = x[torch.randperm(96, generator=gen)[:32]]
        values = []
        for module, optimizer in ((model, opt_sparse), (reference, opt_dense)):
            optimizer.zero_grad()
            loss = module.loss(batch)
            total = loss.total if isinstance(loss, PathwayAELoss) else loss
            total.backward()
            optimizer.step()
            values.append(float(total.item()))
        assert values[0] == pytest.approx(values[1], rel=1e-12)

    w_e = reference.w_e.detach()
    v_d = reference.v_d.detach()
    assert bool((w_e[~mask] == 0).all()) and bool((v_d[~mask] == 0).all())
    torch.testing.assert_close(
        model.encoder.parameter_matrix().detach(), w_e, rtol=0, atol=1e-12
    )
    torch.testing.assert_close(
        model.decoder.parameter_matrix().detach(), v_d, rtol=0, atol=1e-12
    )
    for ours, theirs in zip(
        list(model.dense_encoder.parameters()) + list(model.dense_decoder.parameters()),
        list(reference.dense_encoder.parameters())
        + list(reference.dense_decoder.parameters()),
        strict=True,
    ):
        torch.testing.assert_close(ours.detach(), theirs.detach(), rtol=0, atol=1e-12)
    # And it moved: the comparison is not between two models that stayed put.
    start = _DenseReference(_model(layout, seed=21)).w_e.detach()
    assert float((w_e - start).abs().max()) > 0.1


def test_optimum_without_overlap_is_pc1() -> None:
    """Without overlap each node converges to the PC1 of its proteins.

    The dense block converges to the span of its first ``d_u`` principal
    components, so the minimum of the loss has a closed form.
    """
    rng = np.random.default_rng(11)
    groups = [np.arange(0, 4), np.arange(4, 9), np.arange(9, 15)]
    unassigned = np.arange(15, 21)
    mask = np.zeros((21, 3), dtype=bool)
    for node, rows in enumerate(groups):
        mask[rows, node] = True
    n = 300
    blocks = []
    for size in (4, 5, 6, 6):  # one dominant factor per group, plus noise
        factor = rng.normal(size=(n, 2)) * np.array([2.0, 1.0])
        blocks.append(factor @ rng.normal(size=(2, size)) + rng.normal(size=(n, size)))
    data = np.concatenate(blocks, axis=1)
    data = (data - data.mean(axis=0)) / data.std(axis=0)
    x = torch.from_numpy(data)

    model = PathwayAutoencoder(
        mask, unassigned, d_u=2, generator=torch.Generator().manual_seed(11)
    ).double()
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=2000,
        tolerance_grad=1e-12,
        tolerance_change=1e-16,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = model.loss(x).total
        loss.backward()
        return loss

    for _ in range(3):
        optimizer.step(closure)

    residual = 0.0
    w_e = model.encoder.masked_weight().detach().numpy()
    w_d = model.decoder.masked_weight().detach().numpy()
    for node, rows in enumerate(groups):
        eigenvalues, eigenvectors = np.linalg.eigh(data[:, rows].T @ data[:, rows] / n)
        pc1 = eigenvectors[:, -1]
        residual += eigenvalues[:-1].sum()
        direction = w_d[rows, node]
        assert abs(direction @ pc1) == pytest.approx(1.0, abs=1e-6)
        # The encoder of the node is its decoder direction: z = d' x.
        np.testing.assert_allclose(w_e[rows, node], direction, atol=1e-5)
    eigenvalues = np.linalg.eigvalsh(data[:, unassigned].T @ data[:, unassigned] / n)
    residual += eigenvalues[:-2].sum()
    assert model.reconstruction_error(x) == pytest.approx(residual / 21, rel=1e-8)
    assert model.max_abs_outside_mask() == 0.0


# -----------------------------------------------------------------------------
# Initialization.
# -----------------------------------------------------------------------------


def test_initialization_rules() -> None:
    """Masked layers: Xavier scaled by node size; dense block: plain Xavier."""
    layout = _Layout(n_features=60, n_unassigned=12, n_nodes=7, seed=12)
    model = _model(layout, seed=12, d_u=5, double=False)
    mask = layout.assigned_mask
    bounds = xavier_bounds_by_node(mask)
    n_a, n_u = len(layout.assigned), len(layout.unassigned)
    np.testing.assert_allclose(
        bounds.numpy(),
        math.sqrt(6.0 / (n_a + 7)) * np.sqrt(n_a / layout.mask.sum(axis=0)),
        rtol=1e-6,
    )

    n_connections = int(layout.mask.sum())
    for layer in (model.encoder, model.decoder):
        assert layer.weight.shape == (n_connections,)  # only the connections
        weight = layer.parameter_matrix().detach()
        assert weight.shape == (n_a, 7)  # both in the orientation of the mask
        assert bool((weight[~mask] == 0).all())
        assert bool((weight[mask] != 0).all())
        assert bool((weight.abs() <= bounds).all())
    # Two independent draws, not tied weights.
    assert not torch.equal(model.encoder.weight, model.decoder.weight)

    dense_bound = math.sqrt(6.0 / (n_u + 5))
    assert isinstance(model.dense_encoder, MaskedLinear)
    assert model.dense_encoder.weight.shape == (n_u, 5)
    assert model.dense_decoder.weight.shape == (5, n_u)
    for layer in (model.dense_encoder, model.dense_decoder):
        assert bool(layer.mask.all())
        assert float(layer.weight.detach().abs().max()) <= dense_bound
        assert float(layer.weight.detach().abs().max()) > 0.8 * dense_bound

    biases = [
        model.encoder.bias,
        model.decoder.bias,
        model.dense_encoder.bias,
        model.dense_decoder.bias,
    ]
    assert all(b is not None and bool((b == 0).all()) for b in biases)
    assert isinstance(model.encoder, MaskedEncoder)
    assert isinstance(model.decoder, UnitNormMaskedDecoder)


def test_decoder_free_parameter_starts_with_the_same_norm_in_every_node() -> None:
    """E||V_d[:, j]||^2 = 2p / (p + K) whatever the size of node j."""
    n_in, sizes, per_size = 1500, [5, 50, 200], 150
    n_out = len(sizes) * per_size
    rng = np.random.default_rng(13)
    mask = np.zeros((n_in, n_out), dtype=bool)
    node_size = np.repeat(sizes, per_size)
    for node, size in enumerate(node_size):
        mask[rng.choice(n_in, size=size, replace=False), node] = True
    decoder = UnitNormMaskedDecoder(
        n_out, n_in, mask, generator=torch.Generator().manual_seed(13)
    )
    squared = decoder.column_norms().numpy() ** 2
    target = 2.0 * n_in / (n_in + n_out)
    for size in sizes:
        assert squared[node_size == size].mean() == pytest.approx(target, rel=0.1)
    norms = decoder.masked_weight().detach().norm(dim=0)
    torch.testing.assert_close(norms, torch.ones(n_out), rtol=0, atol=1e-5)


def test_initialization_is_reproducible_and_independent_by_block() -> None:
    layout = _Layout(seed=14)
    other_layout = _Layout(n_features=55, n_unassigned=9, n_nodes=11, seed=15)

    def build(seed: int, source: _Layout = layout, **kwargs: object) -> dict:
        model = _model(source, seed=seed, double=False, **kwargs)
        return {key: value.clone() for key, value in model.state_dict().items()}

    first, second, different = build(14), build(14), build(15)
    assert all(torch.equal(first[key], second[key]) for key in first)
    for key in ("encoder.weight", "decoder.weight", "dense_encoder.weight"):
        assert not torch.equal(first[key], different[key])

    # The global generator gives the same model as an explicit one, and
    # building a model advances it by the same draws whatever the shapes.
    torch.manual_seed(14)
    from_global = PathwayAutoencoder(layout.mask, layout.unassigned, d_u=3)
    after_small = torch.rand(4)
    built = from_global.state_dict()
    assert all(torch.equal(built[key], first[key]) for key in first)
    torch.manual_seed(14)
    PathwayAutoencoder(other_layout.mask, other_layout.unassigned, d_u=32)
    assert torch.equal(torch.rand(4), after_small)
    # With an explicit generator the global one is not touched.
    torch.manual_seed(99)
    untouched = torch.rand(4)
    torch.manual_seed(99)
    build(14)
    assert torch.equal(torch.rand(4), untouched)

    # Each block depends on the seed and on its own shape only.
    wide = build(14, d_u=8)
    assert torch.equal(wide["encoder.weight"], first["encoder.weight"])
    assert torch.equal(wide["decoder.weight"], first["decoder.weight"])
    assert wide["dense_encoder.weight"].shape != first["dense_encoder.weight"].shape
    relu = build(14, activation="relu")
    assert all(torch.equal(relu[key], first[key]) for key in first)

    # `reset_parameters` redraws the model that the same generator builds.
    model = _model(layout, seed=3, double=False)
    model.reset_parameters(torch.Generator().manual_seed(14))
    assert all(
        torch.equal(value, first[key]) for key, value in model.state_dict().items()
    )
    assert model.max_abs_outside_mask() == 0.0


# -----------------------------------------------------------------------------
# Sizes, configuration and the numpy interface.
# -----------------------------------------------------------------------------


def test_parameter_counts() -> None:
    layout = _Layout(n_dropped=3, seed=16)
    model = _model(layout, seed=16, d_u=4)
    n_a, n_u = len(layout.assigned), len(layout.unassigned)
    connections = int(layout.mask.sum())
    counts = model.parameter_counts()
    assert counts == {
        "encoder": connections + layout.n_nodes,
        "decoder": connections + n_a,
        "dense_block": 2 * n_u * 4 + 4 + n_u,
        "total": 2 * connections + layout.n_nodes + n_a + 2 * n_u * 4 + 4 + n_u,
    }
    assert model.n_effective_parameters == counts["total"]
    # Only the parameters that can change are stored (ADR-0029); the dense
    # matrices used before it held the masked entries too.
    assert sum(p.numel() for p in model.parameters()) == counts["total"]
    assert n_a * layout.n_nodes > connections
    assert "dropped=3" in repr(model) and "d_u=4" in repr(model)
    assert "connections=" in repr(model.decoder)


def test_config_follows_adr_0022() -> None:
    """`configs/model/pathway_ae.yaml`: items 2, 3, 8, 9 and 13 of the ADR."""
    cfg = OmegaConf.load(_MODEL_CONFIG)
    assert cfg.name == "pathway_ae"
    assert cfg.activation == "identity"
    assert cfg.non_negative_encoder is False
    assert cfg.decoder_normalization == DECODER_NORMALIZATION
    assert (cfg.max_epochs, cfg.early_stopping_patience) == (200, 20)
    assert cfg.validation_fraction == 0.15
    assert cfg.n_trials == 20
    space = OmegaConf.to_container(cfg.search_space)
    assert space == {
        "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
        "l1_lambda": {"type": "loguniform", "low": 1e-6, "high": 1e-3},
        "l2_lambda": {"type": "loguniform", "low": 1e-8, "high": 1e-3},
        "batch_size": {"type": "categorical", "choices": [32, 64]},
        "d_u": {"type": "categorical", "choices": [8, 16, 32]},
    }
    for removed in ("dropout", "weight_decay", "use_unassigned_node", "epochs"):
        assert removed not in cfg
    # The defaults are points of the search space.
    for key in ("lr", "l1_lambda", "l2_lambda"):
        assert space[key]["low"] <= cfg[key] <= space[key]["high"]
    assert cfg.batch_size in space["batch_size"]["choices"]
    assert cfg.d_u in space["d_u"]["choices"]

    layout = _Layout(seed=17)
    model = PathwayAutoencoder.from_config(cfg, layout.mask, layout.unassigned)
    assert (model.d_u, model.activation) == (16, "identity")
    assert (model.l1_lambda, model.l2_lambda) == (1e-4, 1e-5)
    assert not model.non_negative_encoder
    tuned = PathwayAutoencoder.from_config(
        cfg, layout.mask, layout.unassigned, d_u=8, l1_lambda=3e-6, l2_lambda=0.0
    )
    assert (tuned.d_u, tuned.l1_lambda, tuned.l2_lambda) == (8, 3e-6, 0.0)
    same = PathwayAutoencoder.from_config(
        cfg,
        layout.mask,
        layout.unassigned,
        generator=torch.Generator().manual_seed(1),
    )
    direct = PathwayAutoencoder(
        layout.mask,
        layout.unassigned,
        d_u=16,
        generator=torch.Generator().manual_seed(1),
    )
    assert torch.equal(same.encoder.weight, direct.encoder.weight)

    variant = OmegaConf.to_container(cfg)
    assert isinstance(variant, dict)
    variant.update(activation="relu", non_negative_encoder=True)
    explored = PathwayAutoencoder.from_config(variant, layout.mask, layout.unassigned)
    assert explored.activation == "relu" and explored.non_negative_encoder
    variant["decoder_normalization"] = "none"
    with pytest.raises(ValueError, match="unit_columns"):
        PathwayAutoencoder.from_config(variant, layout.mask, layout.unassigned)


def test_numpy_interface() -> None:
    layout = _Layout(n_dropped=2, seed=18)
    model = _model(layout, seed=18, double=False)
    x = _data(12, 40, seed=18).float()
    expected = torch.cat(model.encode(x), dim=1).detach().numpy()

    read_only = x.numpy().copy()
    read_only.setflags(write=False)
    inputs = {
        "numpy": x.numpy(),
        "numpy float64": x.double().numpy(),
        "numpy read-only": read_only,
        "tensor": x,
        "tensor with grad": x.clone().requires_grad_(True),
        "pandas": pd.DataFrame(x.numpy()),
    }
    for name, value in inputs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            latents = model.latents(value)
            reconstruction = model.reconstruct(value)
        assert isinstance(latents, np.ndarray), name
        assert latents.dtype == np.float32 and latents.shape == (12, 9), name
        np.testing.assert_allclose(latents, expected, rtol=1e-6, err_msg=name)
        assert reconstruction.dtype == np.float32, name
        assert reconstruction.shape == (12, 40), name
    assert all(p.grad is None for p in model.parameters())  # no graph was built

    out = model(x)
    np.testing.assert_array_equal(
        reconstruction[:, layout.assigned], out.x_hat_assigned.detach().numpy()
    )
    np.testing.assert_array_equal(
        reconstruction[:, layout.unassigned], out.x_hat_unassigned.detach().numpy()
    )
    assert np.isnan(reconstruction[:, layout.dropped]).all()
    error = model.reconstruction_error(x.numpy())
    assert isinstance(error, float)
    assert error == pytest.approx(model.loss(x).reconstruction.item())
    assert model.double().latents(x.numpy()).dtype == np.float64

    with pytest.raises(ValueError, match="2-D with 40 columns"):
        model.latents(x.numpy()[:, :39])
    with pytest.raises(ValueError, match="2-D with 40 columns"):
        model.latents(x.numpy()[0])
    broken = x.numpy().copy()
    broken[3, 7] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        model.latents(broken)
    with pytest.raises(ValueError, match="must have 40 columns"):
        model(x[:, :39])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"activation": "tanh"}, ValueError, "activation must be one of"),
        ({"d_u": 0}, ValueError, "d_u must be a positive integer"),
        ({"d_u": 2.5}, ValueError, "d_u must be a positive integer"),
        ({"d_u": True}, ValueError, "d_u must be a positive integer"),
        ({"l1_lambda": -1e-3}, ValueError, "l1_lambda must be finite"),
        ({"l2_lambda": float("nan")}, ValueError, "l2_lambda must be finite"),
        ({"unassigned": []}, ValueError, "at least one unassigned protein"),
        ({"unassigned": np.zeros(40, dtype=bool)}, ValueError, "at least one"),
        ({"unassigned": np.zeros(39, dtype=bool)}, ValueError, "one entry per input"),
        ({"unassigned": [0, 40]}, ValueError, r"must be in \[0, 40\)"),
        ({"unassigned": [-1]}, ValueError, r"must be in \[0, 40\)"),
        ({"unassigned": [3, 3]}, ValueError, "repeated"),
        ({"unassigned": [1.0, 2.0]}, TypeError, "row indices or booleans"),
        ({"unassigned": [[1, 2]]}, ValueError, "must be 1-D"),
        ({"mask": np.zeros(40, dtype=bool)}, ValueError, "non-empty 2-D matrix"),
        ({"mask": [[True]]}, ValueError, "non-empty 2-D matrix"),
        ({"mask": np.zeros((40, 0), dtype=bool)}, ValueError, "non-empty 2-D matrix"),
        ({"mask": np.zeros((40, 6), dtype=bool)}, ValueError, "no connection"),
        ({"mask": np.full((40, 6), 2)}, ValueError, "only 0 and 1"),
    ],
)
def test_bad_arguments_raise(
    kwargs: dict[str, object], error: type[Exception], match: str
) -> None:
    mask = np.zeros((40, 6), dtype=bool)
    mask[:30] = True
    arguments: dict[str, object] = {"mask": mask, "unassigned": np.arange(30, 40)}
    arguments.update(kwargs)
    with pytest.raises(error, match=match):
        PathwayAutoencoder(**arguments)  # type: ignore[arg-type]


def test_decoder_layer_alone() -> None:
    """Sizes, an empty node and bad arguments of the decoder layer."""
    mask = np.zeros((6, 3), dtype=bool)
    mask[[0, 1, 2], 0] = True
    mask[[2, 3], 1] = True  # node 2 has no protein; proteins 4 and 5 no node
    decoder = UnitNormMaskedDecoder(
        3, 6, sparse.csr_matrix(mask), generator=torch.Generator().manual_seed(19)
    )
    assert decoder.n_connections == 5
    assert decoder.n_effective_parameters == 5 + 6
    assert repr(decoder) == (
        "UnitNormMaskedDecoder(n_nodes=3, out_features=6, connections=5)"
    )
    w_d = decoder.masked_weight().detach()
    torch.testing.assert_close(w_d.norm(dim=0), torch.tensor([1.0, 1.0, 0.0]))
    with torch.no_grad():
        decoder.bias.copy_(torch.arange(6.0))
    z = torch.randn(4, 3, generator=torch.Generator().manual_seed(19))
    out = decoder(z)
    assert out.shape == (4, 6) and decoder(z[0]).shape == (6,)
    assert torch.equal(out[:, 4:], torch.tensor([4.0, 5.0]).expand(4, 2))
    changed = z.clone()
    changed[:, 2] += 10.0  # the empty node reconstructs nothing
    assert torch.equal(decoder(changed), out)
    out.square().sum().backward()
    assert decoder.weight.grad is not None
    assert bool(torch.isfinite(decoder.weight.grad).all())

    with pytest.raises(ValueError, match="looks transposed"):
        UnitNormMaskedDecoder(6, 3, mask)
    with pytest.raises(ValueError, match="must be positive"):
        UnitNormMaskedDecoder(0, 6, mask)


# -----------------------------------------------------------------------------
# Real masks (metadata only; skipped when the mask files are absent).
# -----------------------------------------------------------------------------

_REAL_FILES = ("expert_tau1.npz", "perm_s0001.npz", "unassigned_rows.npy")
_skip_without_masks = pytest.mark.skipif(
    not all((_MASKS_DIR / name).exists() for name in _REAL_FILES),
    reason="real mask artifacts absent (run scripts/05_build_masks.py)",
)


@_skip_without_masks
def test_real_expert_mask_parameter_count() -> None:
    """About 130,000 parameters with K = 576 and d_u = 16."""
    mask = sparse.load_npz(_MASKS_DIR / "expert_tau1.npz")
    unassigned = np.load(_MASKS_DIR / "unassigned_rows.npy")
    cfg = OmegaConf.load(_MODEL_CONFIG)
    model = PathwayAutoencoder.from_config(
        cfg, mask, unassigned, generator=torch.Generator().manual_seed(42)
    )
    assert (model.n_features, model.n_nodes, model.d_u) == (7005, 576, 16)
    assert (model.n_assigned, model.n_unassigned, model.n_dropped) == (5305, 1700, 0)
    assert model.unassigned_index.tolist() == sorted(unassigned.tolist())
    assert model.parameter_counts() == {
        "encoder": 35434 + 576,
        "decoder": 35434 + 5305,
        "dense_block": 2 * 1700 * 16 + 16 + 1700,
        "total": 132865,
    }
    assert model.n_effective_parameters == pytest.approx(130_000, rel=0.05)
    # Stored as such (ADR-0029): the dense layers held 6,173,357 entries.
    assert sum(p.numel() for p in model.parameters()) == 132865
    sizes = model.node_sizes
    assert int(sizes.min()) >= 5 and int(sizes.max()) <= 200  # ADR-0015
    assert float(sizes.double().median()) == 50.0

    # The other sizes of the search space: only the dense block changes.
    for d_u, total in ((8, 105657), (32, 187281)):
        other = PathwayAutoencoder(mask, unassigned, d_u=d_u)
        assert other.n_effective_parameters == total
        assert total == 36010 + 40739 + 2 * 1700 * d_u + d_u + 1700


@_skip_without_masks
def test_real_masks_forward_and_training_steps() -> None:
    """The expert mask and a permuted one: same network, a few Adam steps."""
    unassigned = np.load(_MASKS_DIR / "unassigned_rows.npy")
    expert_mask = sparse.load_npz(_MASKS_DIR / "expert_tau1.npz")
    permuted_mask = sparse.load_npz(_MASKS_DIR / "perm_s0001.npz")

    def build(mask: sparse.spmatrix) -> PathwayAutoencoder:
        return PathwayAutoencoder(
            mask,
            unassigned,
            d_u=16,
            l1_lambda=1e-4,
            l2_lambda=1e-5,
            generator=torch.Generator().manual_seed(42),
        )

    expert, permuted = build(expert_mask), build(permuted_mask)
    # Same sizes, same dense block, and the same starting weight wherever the
    # two masks share a connection (the node sizes are identical).
    assert permuted.parameter_counts() == expert.parameter_counts()
    assert torch.equal(permuted.assigned_index, expert.assigned_index)
    assert torch.equal(permuted.node_sizes, expert.node_sizes)
    assert torch.equal(permuted.dense_encoder.weight, expert.dense_encoder.weight)
    assert torch.equal(permuted.dense_decoder.weight, expert.dense_decoder.weight)
    shared = expert.mask & permuted.mask
    assert 0 < int(shared.sum()) < expert.encoder.n_connections
    for layer in ("encoder", "decoder"):
        ours = getattr(expert, layer).parameter_matrix().detach()
        theirs = getattr(permuted, layer).parameter_matrix().detach()
        assert torch.equal(ours[shared], theirs[shared])

    x = torch.randn(16, 7005, generator=torch.Generator().manual_seed(42))
    out = expert(x)
    assert out.x_hat_assigned.shape == (16, 5305)
    assert out.x_hat_unassigned.shape == (16, 1700)
    assert (out.z.shape, out.u.shape) == ((16, 576), (16, 16))
    assert expert.latents(x).shape == (16, 592)
    # Same starting variance for every pathway node, about 1.80.
    wide = torch.randn(512, 7005, generator=torch.Generator().manual_seed(43))
    variance = torch.from_numpy(expert.latents(wide)[:, :576]).var(dim=0)
    assert float(variance.mean()) == pytest.approx(2 * 5305 / (5305 + 576), rel=0.05)

    for model in (expert, permuted):
        losses = _train(model, x, 5)
        assert losses[-1] < losses[0]
        assert model.max_abs_outside_mask() == 0.0
        norms = model.decoder.masked_weight().detach().norm(dim=0)
        torch.testing.assert_close(norms, torch.ones(576), rtol=0, atol=1e-5)
        l1, l2 = model.encoder_penalties()
        w_e = model.encoder.masked_weight().detach()
        assert l1.item() == pytest.approx(w_e.abs().sum().item(), rel=1e-5)
        assert l2.item() == pytest.approx((w_e**2).sum().item(), rel=1e-5)
