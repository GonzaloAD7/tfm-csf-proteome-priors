"""Tests of the masked linear layer (ADR-0022).

Synthetic data only. One test builds the layer on the real expert mask
(``data/processed/masks/``: pathway metadata, no patient data) and auto-skips
when the mask files are absent, so the suite runs on a fresh clone.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse
from torch import nn

from tfm.models.layers import (
    MaskedLinear,
    as_bool_mask,
    masked_xavier_uniform,
    xavier_bounds_by_node,
)

_MASKS_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "masks"

# -----------------------------------------------------------------------------
# Synthetic fixtures.
# -----------------------------------------------------------------------------


def _random_mask(
    n_in: int, n_out: int, density: float = 0.3, seed: int = 0
) -> np.ndarray:
    """Random boolean mask in which every node and every input is connected."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n_in, n_out)) < density
    mask[rng.integers(n_in, size=n_out), np.arange(n_out)] = True
    mask[np.arange(n_in), rng.integers(n_out, size=n_in)] = True
    mask[0, 0] = False  # at least one entry outside the mask
    mask[1, 0] = True
    mask[0, 1] = True
    return mask


def _regression_data(
    n: int, n_in: int, n_out: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and targets from a dense linear map plus noise."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, n_in, generator=gen)
    true_w = torch.randn(n_in, n_out, generator=gen)
    y = x @ true_w + 0.1 * torch.randn(n, n_out, generator=gen)
    return x, y


def _mse(layer: MaskedLinear, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((layer(x) - y) ** 2).mean()


def _mse_with_penalties(
    layer: MaskedLinear, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The autoencoder's loss shape: error + L1 + L2 on ``W * M``."""
    w = layer.masked_weight()
    return _mse(layer, x, y) + 1e-3 * w.abs().sum() + 1e-3 * (w**2).sum()


def _mse_with_raw_l1(
    layer: MaskedLinear, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """A penalty written on the raw weight, masked entries included."""
    return _mse(layer, x, y) + 1e-3 * layer.weight.abs().sum()


_LossFn = Callable[[MaskedLinear, torch.Tensor, torch.Tensor], torch.Tensor]
_OptimizerFn = Callable[[MaskedLinear], torch.optim.Optimizer]

_TRAINING_SETUPS: dict[str, tuple[_OptimizerFn, _LossFn]] = {
    "adam": (lambda m: torch.optim.Adam(m.parameters(), lr=1e-2), _mse),
    "adam_l1_l2_on_masked_weight": (
        lambda m: torch.optim.Adam(m.parameters(), lr=1e-2),
        _mse_with_penalties,
    ),
    "adam_l1_on_raw_weight": (
        lambda m: torch.optim.Adam(m.parameters(), lr=1e-2),
        _mse_with_raw_l1,
    ),
    "adam_weight_decay": (
        lambda m: torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-2),
        _mse,
    ),
    "adam_amsgrad": (
        lambda m: torch.optim.Adam(m.parameters(), lr=1e-2, amsgrad=True),
        _mse,
    ),
    "adamw": (
        lambda m: torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=1e-2),
        _mse,
    ),
    "sgd_momentum": (
        lambda m: torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.9),
        _mse,
    ),
}


# -----------------------------------------------------------------------------
# Core tests.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("setup", sorted(_TRAINING_SETUPS))
def test_masked_linear_zeros_stay_zero(setup: str) -> None:
    """After 100 optimizer steps the weights outside the mask are exactly 0."""
    make_optimizer, loss_fn = _TRAINING_SETUPS[setup]
    n_in, n_out = 30, 8
    mask = _random_mask(n_in, n_out)
    outside = torch.from_numpy(~mask)
    x, y = _regression_data(64, n_in, n_out)

    torch.manual_seed(0)
    layer = MaskedLinear(n_in, n_out, mask)
    initial = layer.weight.detach().clone()
    assert outside.any()
    assert bool((initial[outside] == 0).all())

    optimizer = make_optimizer(layer)
    losses = []
    for _ in range(100):
        optimizer.zero_grad()
        loss = loss_fn(layer, x, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    final = layer.weight.detach()
    assert bool((final[outside] == 0).all())
    assert layer.max_abs_outside_mask() == 0.0
    # The layer did train: every weight inside the mask moved, the loss fell.
    assert bool((final[~outside] != initial[~outside]).all())
    assert losses[-1] < losses[0]
    assert layer.bias is not None
    assert bool((layer.bias.detach() != 0).all())


def test_gradient_flow_through_mask() -> None:
    """The gradient reaches every connection and nothing else."""
    n_in, n_out = 12, 5
    mask = _random_mask(n_in, n_out, seed=1)
    mask_t = torch.from_numpy(mask)
    torch.manual_seed(1)
    layer = MaskedLinear(n_in, n_out, mask).double()
    assert layer.mask.dtype == torch.bool  # `.double()` leaves the buffer alone
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(7, n_in, generator=gen, dtype=torch.float64, requires_grad=True)
    target = torch.randn(7, n_out, generator=gen, dtype=torch.float64)

    out = layer(x)
    loss = ((out - target) ** 2).sum()
    loss.backward()

    # Gradient of W = dense gradient * M: zero outside, non-zero inside.
    upstream = 2.0 * (out.detach() - target)
    dense_grad = x.detach().T @ upstream
    assert layer.weight.grad is not None
    assert bool((layer.weight.grad[~mask_t] == 0).all())
    assert bool((layer.weight.grad[mask_t] != 0).all())
    torch.testing.assert_close(layer.weight.grad, dense_grad * mask_t)
    assert layer.bias is not None and layer.bias.grad is not None
    torch.testing.assert_close(layer.bias.grad, upstream.sum(dim=0))

    # Gradient of the inputs flows back through the connections only.
    assert x.grad is not None
    torch.testing.assert_close(x.grad, upstream @ layer.masked_weight().detach().T)

    # d out_j / d x_i = (W * M)_ij: node j ignores an unconnected input i.
    sample = torch.randn(n_in, generator=gen, dtype=torch.float64)
    jacobian = torch.autograd.functional.jacobian(layer, sample)
    assert isinstance(jacobian, torch.Tensor)
    assert bool((jacobian.T[~mask_t] == 0).all())
    assert bool((jacobian.T[mask_t] != 0).all())
    torch.testing.assert_close(jacobian.T, layer.masked_weight().detach())

    # Numerical check of the analytic gradients (inputs, weight and bias).
    def as_function(
        inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        result = torch.func.functional_call(
            layer, {"weight": weight, "bias": bias}, (inputs,)
        )
        assert isinstance(result, torch.Tensor)
        return result

    weight = layer.weight.detach().clone().requires_grad_(True)
    bias = torch.randn(n_out, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        as_function, (x.detach().requires_grad_(True), weight, bias)
    )


def test_full_mask_equals_dense() -> None:
    """With every connection allowed the layer is ``torch.nn.Linear``."""
    n_in, n_out = 9, 4
    torch.manual_seed(3)
    layer = MaskedLinear(n_in, n_out, np.ones((n_in, n_out), dtype=bool)).double()
    dense = nn.Linear(n_in, n_out).double()
    assert layer.bias is not None
    with torch.no_grad():
        layer.bias.copy_(dense.bias)
        dense.weight.copy_(layer.weight.T)
    x, y = _regression_data(40, n_in, n_out, seed=3)
    x, y = x.double(), y.double()

    torch.testing.assert_close(layer(x), dense(x), rtol=0, atol=1e-12)

    opt_masked = torch.optim.Adam(layer.parameters(), lr=1e-2)
    opt_dense = torch.optim.Adam(dense.parameters(), lr=1e-2)
    for _ in range(50):
        for module, optimizer in ((layer, opt_masked), (dense, opt_dense)):
            optimizer.zero_grad()
            ((module(x) - y) ** 2).mean().backward()
            optimizer.step()
    assert layer.weight.grad is not None and dense.weight.grad is not None
    torch.testing.assert_close(
        layer.weight.grad, dense.weight.grad.T, rtol=0, atol=1e-10
    )
    torch.testing.assert_close(layer.weight, dense.weight.T, rtol=0, atol=1e-10)
    torch.testing.assert_close(layer.bias, dense.bias, rtol=0, atol=1e-10)
    torch.testing.assert_close(layer(x), dense(x), rtol=0, atol=1e-10)

    # The initialization is then plain Xavier uniform: same bound everywhere.
    assert layer.max_abs_outside_mask() == 0.0
    assert layer.n_connections == n_in * n_out
    torch.testing.assert_close(
        xavier_bounds_by_node(layer.mask),
        torch.full((n_out,), math.sqrt(6.0 / (n_in + n_out))),
    )


# -----------------------------------------------------------------------------
# Initialization.
# -----------------------------------------------------------------------------


def test_initialization_zero_outside_bounded_inside() -> None:
    mask = _random_mask(40, 10, seed=4)
    mask_t = torch.from_numpy(mask)
    torch.manual_seed(4)
    layer = MaskedLinear(40, 10, mask)
    weight = layer.weight.detach()
    bounds = xavier_bounds_by_node(layer.mask)

    assert weight.dtype == torch.float32
    assert bool((weight[~mask_t] == 0).all())
    assert bool((weight[mask_t] != 0).all())
    assert bool((weight.abs() <= bounds).all())  # bound of each column
    assert layer.bias is not None
    assert bool((layer.bias.detach() == 0).all())


def test_initialization_scales_with_node_size() -> None:
    """Every node starts with the same output variance, whatever its size."""
    n_in, sizes, per_size = 2000, [5, 20, 50, 200, 1000], 200
    n_out = len(sizes) * per_size
    rng = np.random.default_rng(5)
    mask = np.zeros((n_in, n_out), dtype=bool)
    node_size = np.repeat(sizes, per_size)
    for j, size in enumerate(node_size):
        mask[rng.choice(n_in, size=size, replace=False), j] = True
    torch.manual_seed(5)
    layer = MaskedLinear(n_in, n_out, mask)
    assert layer.node_sizes.tolist() == node_size.tolist()

    # The rule: a_j = Xavier bound of the dense layer / sqrt(density of j).
    bounds = xavier_bounds_by_node(layer.mask)
    dense_bound = math.sqrt(6.0 / (n_in + n_out))
    expected = dense_bound * np.sqrt(n_in / node_size)
    np.testing.assert_allclose(bounds.numpy(), expected, rtol=1e-5)
    # Expected variance of a node's output with independent unit inputs:
    # s_j * a_j**2 / 3 = 2 n_in / (n_in + n_out), the same for every node.
    target_var = 2.0 * n_in / (n_in + n_out)
    np.testing.assert_allclose(
        node_size * bounds.numpy() ** 2 / 3.0, target_var, rtol=1e-5
    )

    # The drawn weights follow it: second moment per size class, and the
    # variance of the outputs on standard normal inputs.
    weight = layer.weight.detach().numpy()
    gen = torch.Generator().manual_seed(6)
    out = layer(torch.randn(2000, n_in, generator=gen)).detach().numpy()
    for size in sizes:
        cols = node_size == size
        second_moment = (weight[:, cols] ** 2).sum() / mask[:, cols].sum()
        bound = dense_bound * math.sqrt(n_in / size)
        assert second_moment == pytest.approx(bound**2 / 3.0, rel=0.1)
        assert out[:, cols].var(axis=0).mean() == pytest.approx(target_var, rel=0.15)


def test_initialization_is_reproducible() -> None:
    mask = _random_mask(20, 6, seed=7)

    torch.manual_seed(11)
    first = MaskedLinear(20, 6, mask).weight.detach().clone()
    torch.manual_seed(11)
    second = MaskedLinear(20, 6, mask).weight.detach().clone()
    torch.manual_seed(12)
    other = MaskedLinear(20, 6, mask).weight.detach().clone()
    assert torch.equal(first, second)
    assert not torch.equal(first, other)

    # An explicit generator gives the same draw whatever the global state.
    layer = MaskedLinear(20, 6, mask)
    layer.reset_parameters(torch.Generator().manual_seed(13))
    with_generator = layer.weight.detach().clone()
    torch.manual_seed(999)
    layer.reset_parameters(torch.Generator().manual_seed(13))
    assert torch.equal(layer.weight.detach(), with_generator)
    assert layer.max_abs_outside_mask() == 0.0

    # The uniform number behind a connection does not depend on the mask:
    # two masks with the same node sizes share the weights of shared entries.
    rolled = np.roll(mask, 3, axis=0)  # row permutation, column sums kept
    torch.manual_seed(11)
    third = MaskedLinear(20, 6, rolled).weight.detach()
    shared = torch.from_numpy(mask & rolled)
    assert shared.any()
    assert torch.equal(third[shared], first[shared])


def test_constructor_generator_and_shared_draw() -> None:
    """A generator for the constructor, and the draw as a function."""
    mask = _random_mask(20, 6, seed=16)
    mask_t = torch.from_numpy(mask)
    expected = masked_xavier_uniform(mask_t, torch.Generator().manual_seed(21))
    assert expected.dtype == torch.float32 and expected.shape == (20, 6)
    assert bool((expected[~mask_t] == 0).all())
    assert bool((expected.abs() <= xavier_bounds_by_node(mask_t)).all())

    # With a generator the layer does not touch the global one.
    torch.manual_seed(5)
    untouched = torch.rand(3)
    torch.manual_seed(5)
    layer = MaskedLinear(20, 6, mask, generator=torch.Generator().manual_seed(21))
    assert torch.equal(torch.rand(3), untouched)
    assert torch.equal(layer.weight.detach(), expected)
    assert layer.bias is not None and bool((layer.bias == 0).all())

    # Without one it draws the same numbers from the global generator.
    torch.manual_seed(21)
    assert torch.equal(MaskedLinear(20, 6, mask).weight.detach(), expected)
    torch.manual_seed(21)
    assert torch.equal(masked_xavier_uniform(mask_t), expected)


# -----------------------------------------------------------------------------
# Mask handling.
# -----------------------------------------------------------------------------


def test_mask_input_types_agree() -> None:
    mask = _random_mask(15, 4, seed=8)
    expected = torch.from_numpy(mask.copy())
    read_only = mask.copy()
    read_only.setflags(write=False)
    candidates = {
        "numpy bool": mask,
        "numpy int8": mask.astype(np.int8),
        "numpy float": mask.astype(np.float64),
        "numpy read-only": read_only,
        "torch bool": torch.from_numpy(mask.copy()),
        "torch float": torch.from_numpy(mask.astype(np.float32)),
        "scipy csr": sparse.csr_matrix(mask),
        "scipy csc": sparse.csc_matrix(mask),
    }
    for name, candidate in candidates.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            layer = MaskedLinear(15, 4, candidate)
        assert layer.mask.dtype == torch.bool, name
        assert torch.equal(layer.mask, expected), name


def test_mask_is_a_copied_persistent_buffer() -> None:
    mask = _random_mask(15, 4, seed=9)
    source_np = mask.copy()
    source_t = torch.from_numpy(mask.copy())
    layer_np = MaskedLinear(15, 4, source_np)
    layer_t = MaskedLinear(15, 4, source_t)
    source_np[:] = False
    source_t[:] = False
    assert torch.equal(layer_np.mask, torch.from_numpy(mask))
    assert torch.equal(layer_t.mask, torch.from_numpy(mask))

    # A buffer, not a parameter: no gradient, never seen by the optimizer.
    assert not layer_np.mask.requires_grad
    assert {name for name, _ in layer_np.named_parameters()} == {"weight", "bias"}
    assert {name for name, _ in layer_np.named_buffers()} == {"mask"}
    assert set(layer_np.state_dict()) == {"weight", "bias", "mask"}


def test_state_dict_carries_the_mask() -> None:
    mask = _random_mask(15, 4, seed=10)
    other_mask = _random_mask(15, 4, seed=11)
    assert not np.array_equal(mask, other_mask)
    torch.manual_seed(10)
    trained = MaskedLinear(15, 4, mask)
    assert trained.bias is not None
    with torch.no_grad():
        trained.bias.normal_()
    restored = MaskedLinear(15, 4, other_mask)
    restored.load_state_dict(trained.state_dict())

    x = torch.randn(6, 15, generator=torch.Generator().manual_seed(10))
    assert torch.equal(restored.mask, trained.mask)
    assert torch.equal(restored(x), trained(x))
    assert restored.max_abs_outside_mask() == 0.0


@pytest.mark.parametrize(
    ("mask", "error", "match"),
    [
        (np.ones((4, 3), dtype=bool), ValueError, "looks transposed"),
        (np.ones((3, 5), dtype=bool), ValueError, r"got \(3, 5\)"),
        (np.ones(12, dtype=bool), ValueError, "2-D"),
        (np.ones((3, 4, 1), dtype=bool), ValueError, "2-D"),
        (np.full((3, 4), 0.5), ValueError, "only 0 and 1"),
        (np.full((3, 4), 2), ValueError, "only 0 and 1"),
        (np.full((3, 4), np.nan), ValueError, "only 0 and 1"),
        ([[True] * 4] * 3, TypeError, "got list"),
    ],
)
def test_bad_masks_raise(mask: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        MaskedLinear(3, 4, mask)  # type: ignore[arg-type]


def test_bad_sizes_raise() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        MaskedLinear(0, 4, np.ones((0, 4), dtype=bool))
    with pytest.raises(ValueError, match="must be positive"):
        MaskedLinear(3, -1, np.ones((3, 1), dtype=bool))


def test_as_bool_mask_returns_cpu_bool() -> None:
    out = as_bool_mask(np.eye(3, dtype=np.int64), (3, 3))
    assert out.dtype == torch.bool
    assert out.device.type == "cpu"
    assert torch.equal(out, torch.eye(3, dtype=torch.bool))


# -----------------------------------------------------------------------------
# Behaviour of the layer.
# -----------------------------------------------------------------------------


def test_forward_matches_definition_and_shapes() -> None:
    mask = _random_mask(11, 3, seed=12)
    torch.manual_seed(12)
    layer = MaskedLinear(11, 3, mask)
    assert layer.bias is not None
    with torch.no_grad():
        layer.bias.normal_()
    gen = torch.Generator().manual_seed(12)
    x = torch.randn(5, 11, generator=gen)
    expected = x @ (layer.weight * torch.from_numpy(mask)) + layer.bias

    torch.testing.assert_close(layer(x), expected)
    assert layer(x).shape == (5, 3)
    assert layer(x[0]).shape == (3,)
    assert layer(x.reshape(1, 5, 11)).shape == (1, 5, 3)
    torch.testing.assert_close(layer(x[0]), expected[0])


def test_without_bias() -> None:
    mask = _random_mask(11, 3, seed=13)
    torch.manual_seed(13)
    layer = MaskedLinear(11, 3, mask, bias=False)
    x = torch.randn(5, 11, generator=torch.Generator().manual_seed(13))

    assert layer.bias is None
    assert [name for name, _ in layer.named_parameters()] == ["weight"]
    torch.testing.assert_close(layer(x), x @ layer.masked_weight())
    assert layer.n_effective_parameters == layer.n_connections
    assert "bias=False" in repr(layer)
    layer.reset_parameters()  # must not fail without a bias


def test_empty_node_and_unconnected_input() -> None:
    mask = np.zeros((6, 3), dtype=bool)
    mask[[0, 1, 2], 0] = True
    mask[[2, 3], 1] = True  # node 2 has no input; inputs 4 and 5 feed nothing
    torch.manual_seed(14)
    layer = MaskedLinear(6, 3, mask)
    assert layer.bias is not None
    with torch.no_grad():
        layer.bias.copy_(torch.tensor([0.1, 0.2, 0.3]))
    assert xavier_bounds_by_node(layer.mask)[2] == 0
    assert bool(torch.isfinite(layer.weight).all())

    gen = torch.Generator().manual_seed(14)
    x = torch.randn(8, 6, generator=gen)
    out = layer(x)
    assert torch.equal(out[:, 2], torch.full((8,), 0.3))

    changed = x.clone()
    changed[:, 4:] = torch.randn(8, 2, generator=gen)
    assert torch.equal(layer(changed), out)
    changed[:, 3] += 1.0  # input 3 feeds node 1 only
    moved = layer(changed)
    assert torch.equal(moved[:, 0], out[:, 0])
    assert not torch.equal(moved[:, 1], out[:, 1])


def test_counts_and_repr() -> None:
    mask = np.zeros((6, 3), dtype=bool)
    mask[[0, 1, 2], 0] = True
    mask[[2, 3], 1] = True
    mask[5, 2] = True
    layer = MaskedLinear(6, 3, mask)

    assert layer.node_sizes.tolist() == [3, 2, 1]
    assert layer.n_connections == 6
    assert layer.n_effective_parameters == 9
    assert sum(p.numel() for p in layer.parameters()) == 6 * 3 + 3
    assert repr(layer) == (
        "MaskedLinear(in_features=6, out_features=3, connections=6, bias=True)"
    )


def test_max_abs_outside_mask_detects_tampering() -> None:
    mask = _random_mask(10, 4, seed=15)
    layer = MaskedLinear(10, 4, mask)
    assert layer.max_abs_outside_mask() == 0.0
    x = torch.randn(3, 10, generator=torch.Generator().manual_seed(15))
    before = layer(x)
    with torch.no_grad():
        layer.weight[0, 0] = -0.25  # (0, 0) is outside the mask
    assert layer.max_abs_outside_mask() == 0.25
    # The forward pass never reads that entry.
    assert torch.equal(layer(x), before)


# -----------------------------------------------------------------------------
# Real expert mask (metadata only; skipped when the mask files are absent).
# -----------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_MASKS_DIR / "expert_tau1.npz").exists()
    or not (_MASKS_DIR / "unassigned_rows.npy").exists(),
    reason="real mask artifacts absent (run scripts/05_build_masks.py)",
)
def test_real_expert_mask_layer() -> None:
    """The encoder layer of the pathway autoencoder on the expert mask."""
    full = sparse.load_npz(_MASKS_DIR / "expert_tau1.npz")
    unassigned = np.load(_MASKS_DIR / "unassigned_rows.npy")
    assigned = np.setdiff1d(np.arange(full.shape[0]), unassigned)
    mask = full.tocsr()[assigned]
    n_in, n_out = mask.shape
    assert (n_in, n_out) == (5305, 576)  # ADR-0020

    torch.manual_seed(42)
    layer = MaskedLinear(n_in, n_out, mask)
    sizes = layer.node_sizes
    assert layer.n_connections == 35434
    assert layer.n_effective_parameters == 35434 + 576
    assert int(sizes.min()) >= 5 and int(sizes.max()) <= 200  # ADR-0015
    assert float(sizes.double().median()) == 50.0
    assert int(layer.mask.any(dim=1).sum()) == n_in  # every protein is used

    # Same starting variance for every node, small or large.
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(512, n_in, generator=gen)
    variance = layer(x).detach().var(dim=0)
    target = 2.0 * n_in / (n_in + n_out)
    assert float(variance.mean()) == pytest.approx(target, rel=0.05)
    small, large = sizes <= 20, sizes >= 100
    assert float(variance[small].mean()) == pytest.approx(target, rel=0.15)
    assert float(variance[large].mean()) == pytest.approx(target, rel=0.15)

    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
    for _ in range(5):
        optimizer.zero_grad()
        (layer(x) ** 2).mean().backward()
        optimizer.step()
    assert layer.max_abs_outside_mask() == 0.0
