"""Pathway autoencoder (ADR-0022).

One network for the expert, permuted and co-expression variants: only the
mask ``M`` changes. The input ``x`` is
the preprocessed proteome of a fold, with ``n_features`` columns in the row
order of ``M``. The model splits its columns into three groups:

* **assigned** (``x_A``): the rows of ``M`` with at least one connection, in
  mask row order (5,305 with the expert mask and with its permutations);
* **unassigned** (``x_U``): the proteins of the dense block, named by the
  caller (the 1,700 rows of ``unassigned_rows.npy``), the same in every
  variant. None of them may be connected to a node;
* **dropped**: every other protein, i.e. one outside the dense block that no
  node uses. With a co-expression mask these are the assigned proteins that
  fall in no module; they leave ``x_A`` and the loss.

.. code-block:: text

    z    = phi(x_A @ (W_e * M) + b_e)          K nodes
    u    = phi(x_U @ U_e + c_e)                d_u nodes (dense block)
    x_A^ = z @ (W_d * M).T + b_A               columns of W_d * M of norm 1
    x_U^ = u @ U_d.T + b_U
    loss = mean((x - x^)**2)                   patients x (assigned + unassigned)
           + l1 * sum(|W_e * M|) + l2 * sum((W_e * M)**2)

``phi`` is the identity in the primary model (``relu`` is an exploratory
sensitivity) and the latent representation is ``[z, u]``. With the identity
the model is linear end to end (:meth:`PathwayAutoencoder.linear_map`).

**Decoder** (ADR-0022 item 3). Column ``j`` of ``W_d * M`` is the free
parameter ``V_d * M`` divided by its norm, so the scale of a node lives in the
encoder only. The decoder stores ``V_d`` in the orientation of the mask
(proteins x nodes) and applies the normalization to ``z``,
``x_A^ = (z / norms) @ (V_d * M).T + b_A``, which is the same function.

**Non-negative encoder** (item 5, exploratory): ``W_e = softplus(V_e) * M``.

**Penalties** (item 4) are on the encoder only, on its weights inside the
mask.

**Parametrization** (ADR-0029). The masked encoder and decoder
store only the weights of the connections (35,434 each with the expert mask)
as parameter vectors, instead of dense ``(n_assigned, K)`` matrices whose
entries outside the mask are zeros that never move. The model,
its initial weights and its Adam updates are the same: the dense gradient is
0 outside the mask and Adam works entry by entry. Only the floating-point
order of the sums changes. The step is several times faster, because the
dense matrices made it memory-bound (6.2 million entries read and written by
Adam at every step). :class:`tfm.models.layers.MaskedLinear` stays as the
layer of the dense block and as the reference implementation of the masked
product.

**Initialization.** Every masked layer follows ADR-0022 item 7 through
:func:`tfm.models.layers.masked_xavier_uniform`: 0 outside the mask and
``U(-a_j, a_j)`` inside, with ``a_j`` set by the size of node ``j``; biases 0.

* Encoder ``W_e``: that rule.
* Decoder ``V_d``: the same rule on the same mask, an independent draw. The
  normalization makes the bound irrelevant for the function (each column
  starts as a direction with independent uniform coordinates over the node's
  proteins); it only sets the norm of the free parameter, with expected
  square ``2 p / (p + K)`` for every node.
* Dense block ``U_e``, ``U_d``: the same rule with every connection allowed,
  which is the plain Xavier uniform bound ``sqrt(6 / (n_in + n_out))``.
* Non-negative encoder: ``V_e = softplus^-1(|w|)`` with ``w`` the draw of the
  primary encoder, so it starts from the absolute values of that draw.

The four blocks are drawn from four generators whose seeds are the first four
integers of the model's generator (the global torch generator by default).
The start of a block therefore depends on the seed and on its own shape only:
the dense block is identical whatever the mask, the masked layers are
identical whatever ``d_u``, and building a model always advances the global
generator by the same four draws.

The decoder rule, the dense-block rule, the generators per block and the
non-negative start were fixed when the model was written (ADR-0022 names the
rule for masked layers only) and are preregistered.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional

from tfm.models.layers import (
    MaskedLinear,
    MaskLike,
    as_bool_mask,
    masked_xavier_uniform,
)

ACTIVATIONS: Final[tuple[str, ...]] = ("identity", "relu")
"""Activations of the latent nodes; ``identity`` is the primary model."""

DECODER_NORMALIZATION: Final[str] = "unit_columns"
"""The only decoder normalization implemented (ADR-0022 item 3)."""

_N_BLOCKS: Final[int] = 4  # encoder, decoder, dense encoder, dense decoder


class PathwayAEOutput(NamedTuple):
    """Result of a forward pass of :class:`PathwayAutoencoder`."""

    x_hat_assigned: torch.Tensor
    """Reconstruction of ``x_A``, ``(n, n_assigned)``."""
    x_hat_unassigned: torch.Tensor
    """Reconstruction of ``x_U``, ``(n, n_unassigned)``."""
    z: torch.Tensor
    """Pathway nodes, ``(n, n_nodes)``."""
    u: torch.Tensor
    """Dense-block nodes, ``(n, d_u)``."""


class PathwayAELoss(NamedTuple):
    """Loss of :class:`PathwayAutoencoder` and its parts (differentiable)."""

    total: torch.Tensor
    """``reconstruction + l1_lambda * l1 + l2_lambda * l2``."""
    reconstruction: torch.Tensor
    """Squared error averaged over patients and reconstructed proteins."""
    l1: torch.Tensor
    """``sum(|W_e * M|)``, not multiplied by ``l1_lambda``."""
    l2: torch.Tensor
    """``sum((W_e * M)**2)``, not multiplied by ``l2_lambda``."""
    reconstruction_assigned: torch.Tensor
    """Mean squared error of the assigned proteins alone."""
    reconstruction_unassigned: torch.Tensor
    """Mean squared error of the dense block alone."""


def connection_index(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Locate the connections of a mask.

    Args:
        mask: Boolean tensor ``(n_rows, n_nodes)``.

    Returns:
        Two int64 tensors with one entry per connection, in row-major order:
        its position in the flattened matrix and its node (column).
    """
    rows, nodes = torch.nonzero(mask, as_tuple=True)
    return rows * int(mask.shape[1]) + nodes, nodes


def inverse_softplus(values: torch.Tensor) -> torch.Tensor:
    """Return ``v`` with ``softplus(v) = values``, for positive ``values``."""
    return values + torch.log(-torch.expm1(-values))


def _refresh_connection_index(module: nn.Module, incompatible_keys: Any) -> None:
    """``load_state_dict`` hook: the index follows the mask that was loaded."""
    del incompatible_keys
    if isinstance(module, SparseMaskedLayer):
        module.refresh_connection_index()


class SparseMaskedLayer(nn.Module):
    """Parameters on the connections of a fixed mask (ADR-0029).

    Base of the masked encoder and decoder. ``mask`` has the orientation of
    the mask files, proteins x nodes, ``(n_rows, n_nodes)``. The only free
    weights are those of the connections: ``weight`` is a vector with one
    entry per connection, in the row-major order of the mask (the order of
    :func:`connection_index`, i.e. of ``matrix[mask]``). Weights outside the
    mask are not stored at all, so they cannot move; the matrix the layer
    applies is rebuilt from the vector when it is needed
    (:meth:`parameter_matrix`), never in the training step.

    The products are a gather of the inputs of every connection followed by
    an ``index_add`` into the nodes (or the proteins), computed with the
    connections in the first dimension so that every add is a contiguous row.
    Same function and same gradient as the dense product ``x @ (W * M)``
    (tested to 1e-12 in float64); the floating-point sums run in another
    order, so float32 results differ from the dense layer at rounding level.

    Attributes:
        mask: Boolean buffer, saved in the ``state_dict``.
        weight: Parameter ``(n_connections,)``.
        connection_index, connection_row, connection_node: Position in the
            flattened ``(n_rows, n_nodes)`` matrix, protein and node of every
            connection (int64; non-persistent buffers, recomputed whenever
            ``load_state_dict`` replaces the mask).
    """

    n_rows: int
    n_nodes: int
    mask: torch.Tensor
    weight: nn.Parameter
    connection_index: torch.Tensor
    connection_row: torch.Tensor
    connection_node: torch.Tensor

    def __init__(self, n_rows: int, n_nodes: int, mask: MaskLike) -> None:
        super().__init__()
        self.n_rows = n_rows
        self.n_nodes = n_nodes
        self.register_buffer("mask", as_bool_mask(mask, (n_rows, n_nodes)))
        flat, node = connection_index(self.mask)
        self.register_buffer("connection_index", flat, persistent=False)
        self.register_buffer("connection_row", flat // n_nodes, persistent=False)
        self.register_buffer("connection_node", node, persistent=False)
        self.weight = nn.Parameter(torch.empty(int(flat.numel())))
        # torch leaves this method untyped.
        self.register_load_state_dict_post_hook(  # type: ignore[no-untyped-call]
            _refresh_connection_index
        )

    def refresh_connection_index(self) -> None:
        """Recompute the connection buffers from the current mask.

        Raises:
            ValueError: If ``weight`` does not have one entry per connection.
        """
        flat, node = connection_index(self.mask)
        if int(flat.numel()) != int(self.weight.numel()):
            raise ValueError(
                f"the mask has {int(flat.numel())} connections but weight has "
                f"{int(self.weight.numel())} entries"
            )
        device = self.connection_index.device
        self.connection_index = flat.to(device)
        self.connection_row = (flat // self.n_nodes).to(device)
        self.connection_node = node.to(device)

    def _load_from_state_dict(  # type: ignore[no-untyped-def]
        self, state_dict, prefix, local_metadata, strict, missing_keys, *args
    ):
        """Resize ``weight`` when the state holds another mask's connections."""
        incoming = state_dict.get(prefix + "weight")
        if (
            isinstance(incoming, torch.Tensor)
            and incoming.ndim == 1
            and incoming.shape != self.weight.shape
        ):
            self.weight = nn.Parameter(self.weight.detach().new_empty(incoming.shape))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, *args
        )

    def _draw(self, generator: torch.Generator | None) -> torch.Tensor:
        """The initial value of every connection (ADR-0022 item 7).

        One uniform number per entry of the dense matrix, from
        :func:`tfm.models.layers.masked_xavier_uniform`, kept at the
        connections: the same numbers, and the same draws from the generator,
        as :class:`tfm.models.layers.MaskedLinear` on the same mask.
        """
        values = masked_xavier_uniform(self.mask, generator)
        return values.flatten()[self.connection_index.cpu()]

    def _scatter(self, values: torch.Tensor) -> torch.Tensor:
        """Put one value per connection into a ``(n_rows, n_nodes)`` matrix."""
        dense = values.new_zeros(self.n_rows * self.n_nodes)
        return dense.scatter(0, self.connection_index, values).view(
            self.n_rows, self.n_nodes
        )

    def parameter_matrix(self) -> torch.Tensor:
        """The free parameter as a matrix, 0 outside the mask (differentiable)."""
        return self._scatter(self.weight)

    def _rows_to_nodes(self, x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """``x @ (V * M)`` for the matrix ``V * M`` given by ``values``.

        ``x`` is ``(..., n_rows)``; the result is ``(..., n_nodes)``.
        """
        batch = x.shape[:-1]
        xt = x.reshape(-1, self.n_rows).t().contiguous()
        selected = xt.index_select(0, self.connection_row) * values[:, None]
        out = xt.new_zeros(self.n_nodes, int(xt.shape[1]))
        out = out.index_add(0, self.connection_node, selected)
        return out.t().reshape(*batch, self.n_nodes)

    def _nodes_to_rows(self, z: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """``z @ (V * M).T`` for the matrix ``V * M`` given by ``values``.

        ``z`` is ``(..., n_nodes)``; the result is ``(..., n_rows)``.
        """
        batch = z.shape[:-1]
        zt = z.reshape(-1, self.n_nodes).t().contiguous()
        selected = zt.index_select(0, self.connection_node) * values[:, None]
        out = zt.new_zeros(self.n_rows, int(zt.shape[1]))
        out = out.index_add(0, self.connection_row, selected)
        return out.t().reshape(*batch, self.n_rows)

    @property
    def node_sizes(self) -> torch.Tensor:
        """Number of proteins connected to each node (int64, ``n_nodes``)."""
        return self.mask.sum(dim=0)

    @property
    def n_connections(self) -> int:
        """Number of connections, i.e. of entries of ``weight``."""
        return int(self.mask.sum().item())

    def max_abs_outside_mask(self) -> float:
        """Largest absolute free weight outside the current mask.

        The weights are placed at the stored connection positions and read at
        the entries where ``mask`` is False. 0.0 by construction, since only
        connections are stored; it becomes positive if the ``mask`` buffer
        is changed in place without refreshing the connection index, and
        infinite if ``weight`` no longer has one entry per stored connection.
        """
        if int(self.weight.numel()) != int(self.connection_index.numel()):
            return float("inf")
        outside = self.parameter_matrix().detach()[~self.mask]
        if outside.numel() == 0:
            return 0.0
        return float(outside.abs().max().item())


class MaskedEncoder(SparseMaskedLayer):
    """Masked encoder ``z = x_A @ (W_e * M) + b_e`` of the autoencoder.

    Stores only the weights of the connections (:class:`SparseMaskedLayer`,
    ADR-0029). :meth:`connection_weights` is the vector of ``W_e`` on the
    connections, from which the penalties are computed; :meth:`masked_weight`
    rebuilds the matrix ``W_e * M``.

    Args:
        in_features: Number of assigned proteins.
        out_features: Number of nodes ``K``.
        mask: Boolean matrix ``(in_features, out_features)``.
        generator: CPU generator of the initial draw; the global one if
            ``None``.

    Attributes:
        weight: Parameter ``(n_connections,)``: ``W_e`` on the connections.
        bias: Parameter ``b_e``, ``(out_features,)``.
    """

    in_features: int
    out_features: int
    bias: nn.Parameter

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mask: MaskLike,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        if in_features < 1 or out_features < 1:
            raise ValueError(
                "in_features and out_features must be positive; got "
                f"{in_features} and {out_features}"
            )
        super().__init__(in_features, out_features, mask)
        self.in_features = in_features
        self.out_features = out_features
        self.bias = nn.Parameter(torch.empty(out_features))
        self.reset_parameters(generator)

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw the connections with the rule of the masked layers; bias 0."""
        values = self._draw(generator)
        with torch.no_grad():
            self.weight.copy_(values)
            self.bias.zero_()

    def effective(self, raw: torch.Tensor) -> torch.Tensor:
        """Map the free parameter to the weight it defines (here, itself)."""
        return raw

    def connection_weights(self) -> torch.Tensor:
        """Return the entries of ``W_e * M`` inside the mask, as a vector.

        Differentiable; one entry per connection in row-major order. Its
        absolute sum and its sum of squares are the two penalties.
        """
        return self.effective(self.weight)

    def masked_weight(self) -> torch.Tensor:
        """Return ``W_e * M``, ``(in_features, out_features)`` (differentiable)."""
        return self._scatter(self.connection_weights())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer to ``x``, ``(..., in_features)``."""
        return self._rows_to_nodes(x, self.connection_weights()) + self.bias

    @property
    def n_effective_parameters(self) -> int:
        """Connections plus biases: the parameters that can change."""
        return self.n_connections + self.out_features

    def extra_repr(self) -> str:
        """Summary shown by ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"connections={self.n_connections}"
        )


class NonNegativeMaskedEncoder(MaskedEncoder):
    """Encoder with ``W_e = softplus(V_e) * M >= 0`` (ADR-0022 item 5).

    ``weight`` holds the free parameter ``V_e`` on the connections. It starts
    at ``softplus^-1(|w|)``, with ``w`` the draw of the unconstrained encoder
    for the same generator.

    Note:
        ``d W_e / d V_e = 1 - exp(-W_e)``, so a weight near 0 moves slowly:
        the constraint also changes the optimization, not only the sign.
    """

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw ``V_e`` so that ``W_e`` starts at ``|w|`` (class docstring)."""
        super().reset_parameters(generator)
        tiny = torch.finfo(self.weight.dtype).tiny
        with torch.no_grad():
            target = self.weight.abs().clamp_min(tiny)
            self.weight.copy_(inverse_softplus(target))

    def effective(self, raw: torch.Tensor) -> torch.Tensor:
        """Map ``V_e`` to ``softplus(V_e)``."""
        return functional.softplus(raw)


class UnitNormMaskedDecoder(SparseMaskedLayer):
    """Masked decoder ``x_A^ = z @ (W_d * M).T + b_A`` with unit-norm columns.

    Column ``j`` of ``W_d * M`` is ``(V_d * M)[:, j]`` divided by its norm
    (weight reparametrization, ADR-0022 item 3). Only the connections of
    ``V_d`` are stored (:class:`SparseMaskedLayer`, ADR-0029); the mask has
    the orientation proteins x nodes, as in the encoder.

    Args:
        n_nodes: Number of nodes ``K`` (size of ``z``).
        out_features: Number of reconstructed proteins.
        mask: Boolean matrix ``(out_features, n_nodes)``; it is copied.
        generator: CPU generator of the initial draw; the global one if
            ``None``.

    Attributes:
        weight: Parameter ``(n_connections,)``: ``V_d`` on the connections.
        bias: Parameter ``b_A``, ``(out_features,)``.

    Note:
        A node without connections has a zero column and reconstructs
        nothing. A column whose free parameter is exactly 0 on all its
        connections is left at 0 instead of being divided by 0.
    """

    out_features: int
    bias: nn.Parameter

    def __init__(
        self,
        n_nodes: int,
        out_features: int,
        mask: MaskLike,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        if n_nodes < 1 or out_features < 1:
            raise ValueError(
                "n_nodes and out_features must be positive; got "
                f"{n_nodes} and {out_features}"
            )
        super().__init__(out_features, n_nodes, mask)
        self.out_features = out_features
        self.bias = nn.Parameter(torch.empty(out_features))
        self.reset_parameters(generator)

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw ``V_d`` with the rule of the masked layers; biases to 0."""
        values = self._draw(generator)
        with torch.no_grad():
            self.weight.copy_(values)
            self.bias.zero_()

    def _squared_norms(self) -> torch.Tensor:
        """Squared norm of every column of ``V_d * M`` (differentiable)."""
        zeros = self.weight.new_zeros(self.n_nodes)
        return zeros.index_add(0, self.connection_node, self.weight.square())

    def _column_scale(self) -> torch.Tensor:
        """``1 / norm`` of every column of ``V_d * M``; 1 for a zero column."""
        squared = self._squared_norms()
        safe = torch.where(squared > 0, squared, torch.ones_like(squared))
        return safe.rsqrt()

    def column_norms(self) -> torch.Tensor:
        """Norm of every column of the free parameter ``V_d * M`` (detached).

        The columns of :meth:`masked_weight` have norm 1 whatever these are.
        """
        return self._squared_norms().detach().sqrt()

    def masked_weight(self) -> torch.Tensor:
        """Return ``W_d * M``, ``(out_features, n_nodes)``, columns of norm 1."""
        scale = self._column_scale().index_select(0, self.connection_node)
        return self._scatter(self.weight * scale)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct the assigned proteins.

        Args:
            z: Tensor ``(..., n_nodes)``.

        Returns:
            Tensor ``(..., out_features)``.
        """
        return self._nodes_to_rows(z * self._column_scale(), self.weight) + self.bias

    @property
    def n_effective_parameters(self) -> int:
        """Connections plus biases: the parameters that can change.

        The unit norm removes one degree of freedom per non-empty node.
        """
        return self.n_connections + self.out_features

    def extra_repr(self) -> str:
        """Summary shown by ``repr``."""
        return (
            f"n_nodes={self.n_nodes}, out_features={self.out_features}, "
            f"connections={self.n_connections}"
        )


def _as_row_index(rows: npt.ArrayLike, n_features: int) -> npt.NDArray[np.int64]:
    """Validate the rows of the dense block and return them sorted."""
    array = np.asarray(rows)
    if array.ndim != 1:
        raise ValueError(f"unassigned must be 1-D; got {array.ndim} dimension(s)")
    if array.size == 0:
        raise ValueError("the dense block needs at least one unassigned protein")
    if array.dtype == np.bool_:
        if array.shape[0] != n_features:
            raise ValueError(
                "a boolean `unassigned` must have one entry per input column "
                f"({n_features}); got {array.shape[0]}"
            )
        index = np.flatnonzero(array).astype(np.int64)
        if index.size == 0:
            raise ValueError("the dense block needs at least one unassigned protein")
        return index
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(
            f"unassigned must hold row indices or booleans; got dtype {array.dtype}"
        )
    index = array.astype(np.int64)
    if int(index.min()) < 0 or int(index.max()) >= n_features:
        raise ValueError(f"unassigned rows must be in [0, {n_features})")
    unique = np.unique(index)
    if unique.size != index.size:
        raise ValueError("unassigned rows are repeated")
    return unique


def _block_generators(generator: torch.Generator | None) -> list[torch.Generator]:
    """One generator per block, seeded from the first draws of ``generator``."""
    seeds = torch.randint(0, 2**63 - 1, (_N_BLOCKS,), generator=generator)
    return [torch.Generator().manual_seed(int(seed)) for seed in seeds]


class PathwayAutoencoder(nn.Module):
    """Autoencoder whose latent nodes are tied to protein groups by a mask.

    See the module docstring for the model, the loss and the initialization.

    Args:
        mask: Boolean matrix ``(n_features, K)``: proteins (input columns) x
            nodes, as stored in ``data/processed/masks/`` or built by the
            co-expression code. A torch tensor, a numpy array or a
            ``scipy.sparse`` matrix; it is copied.
        unassigned: Input columns of the dense block: row indices (as
            ``unassigned_rows.npy``) or a boolean vector of length
            ``n_features``. None of them may have a connection in ``mask``.
        d_u: Number of nodes of the dense block.
        l1_lambda: Weight of ``sum(|W_e * M|)`` in the loss.
        l2_lambda: Weight of ``sum((W_e * M)**2)`` in the loss.
        activation: ``"identity"`` (primary) or ``"relu"``.
        non_negative_encoder: Use ``W_e = softplus(V_e) * M``.
        generator: CPU generator of the initialization; the global torch
            generator if ``None`` (call ``set_all_seeds`` first).

    Attributes:
        encoder: :class:`MaskedEncoder` over the assigned proteins.
        decoder: :class:`UnitNormMaskedDecoder` over the same mask.
        dense_encoder, dense_decoder: The dense block, as
            :class:`~tfm.models.layers.MaskedLinear` layers with every
            connection allowed.
        assigned_index, unassigned_index, dropped_index: Input columns of each
            group, sorted (int64 buffers, saved in the ``state_dict``).

    Raises:
        ValueError: If the mask is not 2-D, a protein of the dense block is
            connected, no protein is connected, or a setting is out of range.
    """

    n_features: int
    n_nodes: int
    d_u: int
    l1_lambda: float
    l2_lambda: float
    activation: str
    non_negative_encoder: bool
    assigned_index: torch.Tensor
    unassigned_index: torch.Tensor
    dropped_index: torch.Tensor
    encoder: MaskedEncoder
    decoder: UnitNormMaskedDecoder
    dense_encoder: MaskedLinear
    dense_decoder: MaskedLinear

    def __init__(
        self,
        mask: MaskLike,
        unassigned: npt.ArrayLike,
        *,
        d_u: int = 16,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        activation: str = "identity",
        non_negative_encoder: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        shape = tuple(int(size) for size in getattr(mask, "shape", ()))
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(
                "mask must be a non-empty 2-D matrix (proteins x nodes); got "
                f"{type(mask).__name__} with shape {shape}"
            )
        n_features, n_nodes = shape
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {ACTIVATIONS}; got {activation!r}"
            )
        if isinstance(d_u, bool) or not isinstance(d_u, int) or d_u < 1:
            raise ValueError(f"d_u must be a positive integer; got {d_u!r}")
        for name, value in (("l1_lambda", l1_lambda), ("l2_lambda", l2_lambda)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0; got {value!r}")

        full = as_bool_mask(mask, (n_features, n_nodes))
        unassigned_rows = _as_row_index(unassigned, n_features)
        connected = full.any(dim=1).numpy()
        n_connected_block = int(connected[unassigned_rows].sum())
        if n_connected_block:
            raise ValueError(
                f"{n_connected_block} protein(s) of the dense block are "
                "connected to a node of the mask"
            )
        in_block = np.zeros(n_features, dtype=bool)
        in_block[unassigned_rows] = True
        assigned_rows = np.flatnonzero(connected).astype(np.int64)
        dropped_rows = np.flatnonzero(~connected & ~in_block).astype(np.int64)
        if assigned_rows.size == 0:
            raise ValueError("the mask has no connection")

        self.n_features = n_features
        self.n_nodes = n_nodes
        self.d_u = d_u
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.activation = activation
        self.non_negative_encoder = bool(non_negative_encoder)
        self.register_buffer("assigned_index", torch.from_numpy(assigned_rows))
        self.register_buffer("unassigned_index", torch.from_numpy(unassigned_rows))
        self.register_buffer("dropped_index", torch.from_numpy(dropped_rows))

        n_assigned = int(assigned_rows.size)
        n_unassigned = int(unassigned_rows.size)
        assigned_mask = full[self.assigned_index]
        generators = _block_generators(generator)
        encoder_class = (
            NonNegativeMaskedEncoder if non_negative_encoder else MaskedEncoder
        )
        self.encoder = encoder_class(
            n_assigned, n_nodes, assigned_mask, generator=generators[0]
        )
        self.decoder = UnitNormMaskedDecoder(
            n_nodes, n_assigned, assigned_mask, generator=generators[1]
        )
        # The dense block: the same layer with every connection allowed, whose
        # initialization is then plain Xavier uniform.
        self.dense_encoder = MaskedLinear(
            n_unassigned,
            d_u,
            torch.ones(n_unassigned, d_u, dtype=torch.bool),
            generator=generators[2],
        )
        self.dense_decoder = MaskedLinear(
            d_u,
            n_unassigned,
            torch.ones(d_u, n_unassigned, dtype=torch.bool),
            generator=generators[3],
        )

    @classmethod
    def from_config(
        cls,
        model_cfg: Mapping[str, Any],
        mask: MaskLike,
        unassigned: npt.ArrayLike,
        *,
        d_u: int | None = None,
        l1_lambda: float | None = None,
        l2_lambda: float | None = None,
        generator: torch.Generator | None = None,
    ) -> PathwayAutoencoder:
        """Build the model from ``configs/model/pathway_ae.yaml``.

        Args:
            model_cfg: The ``model`` node of the config (keys ``activation``,
                ``non_negative_encoder``, ``decoder_normalization``, ``d_u``,
                ``l1_lambda``, ``l2_lambda``).
            mask: See the class.
            unassigned: See the class.
            d_u: Tuned value; the config's if ``None``.
            l1_lambda: Tuned value; the config's if ``None``.
            l2_lambda: Tuned value; the config's if ``None``.
            generator: See the class.

        Raises:
            ValueError: If ``decoder_normalization`` is not
                :data:`DECODER_NORMALIZATION`.
        """
        normalization = model_cfg["decoder_normalization"]
        if normalization != DECODER_NORMALIZATION:
            raise ValueError(
                f"decoder_normalization must be {DECODER_NORMALIZATION!r} "
                f"(ADR-0022 item 3); got {normalization!r}"
            )
        return cls(
            mask,
            unassigned,
            d_u=int(model_cfg["d_u"] if d_u is None else d_u),
            l1_lambda=float(model_cfg["l1_lambda"] if l1_lambda is None else l1_lambda),
            l2_lambda=float(model_cfg["l2_lambda"] if l2_lambda is None else l2_lambda),
            activation=str(model_cfg["activation"]),
            non_negative_encoder=bool(model_cfg["non_negative_encoder"]),
            generator=generator,
        )

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw every parameter again (module docstring, Initialization).

        Args:
            generator: CPU generator; the global one if ``None``. Four
                integers are drawn from it, one seed per block.
        """
        generators = _block_generators(generator)
        self.encoder.reset_parameters(generators[0])
        self.decoder.reset_parameters(generators[1])
        self.dense_encoder.reset_parameters(generators[2])
        self.dense_decoder.reset_parameters(generators[3])

    # ------------------------------------------------------------------
    # Sizes.
    # ------------------------------------------------------------------

    @property
    def n_assigned(self) -> int:
        """Number of proteins connected to at least one node (``x_A``)."""
        return int(self.assigned_index.numel())

    @property
    def n_unassigned(self) -> int:
        """Number of proteins of the dense block (``x_U``)."""
        return int(self.unassigned_index.numel())

    @property
    def n_dropped(self) -> int:
        """Number of input columns the model ignores."""
        return int(self.dropped_index.numel())

    @property
    def n_latent(self) -> int:
        """Size of the representation ``[z, u]``: ``K + d_u``."""
        return self.n_nodes + self.d_u

    @property
    def mask(self) -> torch.Tensor:
        """The mask of the assigned proteins, ``(n_assigned, K)``."""
        return self.encoder.mask

    @property
    def node_sizes(self) -> torch.Tensor:
        """Number of proteins of each node (int64, ``K``)."""
        return self.encoder.node_sizes

    def parameter_counts(self) -> dict[str, int]:
        """Parameters that can change, by block (connections plus biases).

        The dense weight matrices of the masked layers hold many more entries
        (``sum(p.numel() for p in model.parameters())``), but those outside
        the mask are 0 and never move.
        """
        encoder = self.encoder.n_effective_parameters
        decoder = self.decoder.n_effective_parameters
        dense = (
            self.dense_encoder.n_effective_parameters
            + self.dense_decoder.n_effective_parameters
        )
        return {
            "encoder": encoder,
            "decoder": decoder,
            "dense_block": dense,
            "total": encoder + decoder + dense,
        }

    @property
    def n_effective_parameters(self) -> int:
        """Total of :meth:`parameter_counts`."""
        return self.parameter_counts()["total"]

    def max_abs_outside_mask(self) -> float:
        """Largest absolute weight outside the mask, encoder and decoder.

        Must be 0.0 after every fit: no weight leaves the mask.
        """
        return max(
            self.encoder.max_abs_outside_mask(), self.decoder.max_abs_outside_mask()
        )

    # ------------------------------------------------------------------
    # Forward pass and loss (torch).
    # ------------------------------------------------------------------

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x_A, x_U)``; the dropped columns are in neither.

        Args:
            x: Tensor ``(..., n_features)``.

        Raises:
            ValueError: If the last dimension is not ``n_features``.
        """
        if x.shape[-1] != self.n_features:
            raise ValueError(
                f"x must have {self.n_features} columns; got {x.shape[-1]}"
            )
        x_a = x.index_select(-1, self.assigned_index)
        x_u = x.index_select(-1, self.unassigned_index)
        return x_a, x_u

    def _activate(self, values: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return functional.relu(values)
        return values

    def _encode_parts(
        self, x_a: torch.Tensor, x_u: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z: torch.Tensor = self._activate(self.encoder(x_a))
        u: torch.Tensor = self._activate(self.dense_encoder(x_u))
        return z, u

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the nodes ``(z, u)`` of ``x``, ``(..., K)`` and ``(..., d_u)``."""
        x_a, x_u = self.split(x)
        return self._encode_parts(x_a, x_u)

    def decode(
        self, z: torch.Tensor, u: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the reconstructions ``(x_A^, x_U^)`` of the nodes."""
        x_hat_a: torch.Tensor = self.decoder(z)
        x_hat_u: torch.Tensor = self.dense_decoder(u)
        return x_hat_a, x_hat_u

    def forward(self, x: torch.Tensor) -> PathwayAEOutput:
        """Encode and reconstruct.

        Args:
            x: Tensor ``(..., n_features)``, columns in mask row order.

        Returns:
            The reconstructions of ``x_A`` and ``x_U`` and the nodes ``z``
            and ``u``.
        """
        z, u = self.encode(x)
        x_hat_a, x_hat_u = self.decode(z, u)
        return PathwayAEOutput(x_hat_a, x_hat_u, z, u)

    def encoder_penalties(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(sum|W_e * M|, sum (W_e * M)**2)``, both differentiable."""
        inside = self.encoder.connection_weights()
        return inside.abs().sum(), inside.square().sum()

    def loss(self, x: torch.Tensor) -> PathwayAELoss:
        """Training loss on a batch (ADR-0022 item 4).

        The reconstruction error is the squared error averaged over the
        patients and the ``n_assigned + n_unassigned`` reconstructed proteins,
        so every protein weighs the same; the penalties are on the encoder's
        masked weights only (never the decoder or the dense block).

        Args:
            x: Tensor ``(n, n_features)``.
        """
        x_a, x_u = self.split(x)
        z, u = self._encode_parts(x_a, x_u)
        x_hat_a, x_hat_u = self.decode(z, u)
        squared_a = (x_hat_a - x_a).square()
        squared_u = (x_hat_u - x_u).square()
        n_entries = squared_a.numel() + squared_u.numel()
        reconstruction = (squared_a.sum() + squared_u.sum()) / n_entries
        l1, l2 = self.encoder_penalties()
        total = reconstruction + self.l1_lambda * l1 + self.l2_lambda * l2
        return PathwayAELoss(
            total, reconstruction, l1, l2, squared_a.mean(), squared_u.mean()
        )

    # ------------------------------------------------------------------
    # Numpy interface (no gradient).
    # ------------------------------------------------------------------

    def _as_input(self, x: npt.ArrayLike | torch.Tensor) -> torch.Tensor:
        reference = self.encoder.weight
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
        """Representation ``[z, u]`` of each row.

        Args:
            x: Matrix ``(n, n_features)``: a numpy array, a pandas frame or a
                tensor, columns in mask row order.

        Returns:
            Array ``(n, K + d_u)`` in the model's dtype (float32): the ``K``
            pathway nodes in mask column order, then the dense block.
        """
        with torch.no_grad():
            z, u = self.encode(self._as_input(x))
            return torch.cat([z, u], dim=1).cpu().numpy()

    def reconstruct(self, x: npt.ArrayLike | torch.Tensor) -> npt.NDArray[Any]:
        """Reconstruction of each row, in the input's column order.

        Returns:
            Array ``(n, n_features)``; NaN in the dropped columns, which the
            model does not reconstruct.
        """
        with torch.no_grad():
            out = self(self._as_input(x))
            full = out.z.new_full((out.z.shape[0], self.n_features), float("nan"))
            full[:, self.assigned_index] = out.x_hat_assigned
            full[:, self.unassigned_index] = out.x_hat_unassigned
            result: npt.NDArray[Any] = full.cpu().numpy()
            return result

    def reconstruction_error(self, x: npt.ArrayLike | torch.Tensor) -> float:
        """Mean squared reconstruction error of ``x``, without penalties.

        The quantity that early stopping and the hyperparameter search
        minimize on validation rows. Averaged over the rows and the
        reconstructed proteins, so models that drop a different number of
        proteins are not on the same footing.
        """
        with torch.no_grad():
            return float(self.loss(self._as_input(x)).reconstruction.item())

    def linear_map(self) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        """The model as a linear map, for the identity activation.

        ``latents(x) = x @ weight + bias``. The risk of a linear head on the
        standardized latents, ``eta = beta . (latents - center) / scale``, is
        then ``x @ (weight @ (beta / scale))`` plus a constant: a linear model
        whose coefficients are combinations of the nodes' directions.

        Returns:
            ``weight``, ``(n_features, K + d_u)``: the block of the assigned
            proteins and the pathway nodes is ``W_e * M``, the block of the
            dense block is ``U_e``, and everything else (the cross blocks and
            the rows of the dropped proteins) is 0. ``bias``, ``(K + d_u,)``.

        Raises:
            ValueError: If the activation is not the identity.
        """
        if self.activation != "identity":
            raise ValueError(
                f"the model is linear only with the identity activation; it "
                f"uses {self.activation!r}"
            )
        encoder_bias, dense_bias = self.encoder.bias, self.dense_encoder.bias
        assert encoder_bias is not None and dense_bias is not None
        with torch.no_grad():
            weight = encoder_bias.new_zeros(self.n_features, self.n_latent)
            weight[self.assigned_index, : self.n_nodes] = self.encoder.masked_weight()
            weight[self.unassigned_index, self.n_nodes :] = (
                self.dense_encoder.masked_weight()
            )
            bias = torch.cat([encoder_bias, dense_bias])
            return weight.cpu().numpy(), bias.cpu().numpy()

    def extra_repr(self) -> str:
        """Summary shown by ``repr``."""
        return (
            f"n_features={self.n_features}, assigned={self.n_assigned}, "
            f"unassigned={self.n_unassigned}, dropped={self.n_dropped}, "
            f"nodes={self.n_nodes}, d_u={self.d_u}, activation={self.activation}, "
            f"non_negative_encoder={self.non_negative_encoder}"
        )
