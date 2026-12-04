"""Masked linear layer of the pathway autoencoder (ADR-0022).

:class:`MaskedLinear` is a linear layer whose connections are fixed by a
boolean mask ``M`` of shape ``(in_features, out_features)``, the orientation
of the mask files (proteins x nodes):

.. code-block:: text

    y = x @ (W * M) + b

``W`` has the shape of ``M``, so column ``j`` of ``W * M`` holds the weights
of node ``j`` (``torch.nn.Linear`` stores the transpose). Only ``M`` changes
between the expert, permuted and co-expression variants of the autoencoder.

Since ADR-0029 the masked encoder and decoder of the autoencoder
store only the weights of the connections (``tfm.models.pathway_ae``), with
the same initialization (:func:`masked_xavier_uniform`); this layer remains
the dense block's layer (a full mask) and the reference implementation of
the masked product.

Two properties follow from the product and are tested:

* the output of node ``j`` depends only on the inputs connected to it;
* the gradient of any loss with respect to ``W`` is the dense gradient times
  ``M``, so a weight outside the mask starts at 0, receives a zero gradient
  and is never moved by Adam, AdamW or SGD (with or without weight decay).
  :meth:`MaskedLinear.max_abs_outside_mask` checks that no weight leaves the mask.

Initialization (ADR-0022 item 7, "Xavier scaled by node size"). Node ``j``
has ``s_j`` connected inputs out of ``in_features``. Its weights are drawn
from ``U(-a_j, a_j)`` with

.. code-block:: text

    a_j = sqrt(6 / (in_features + out_features)) * sqrt(in_features / s_j)

that is, the Xavier (Glorot) uniform bound of the dense layer divided by the
square root of the node's density ``s_j / in_features``. With independent
unit-variance inputs every node then starts with the same output variance,
``2 * in_features / (in_features + out_features)``, whatever its size, and
with a full mask the rule is exactly ``torch.nn.init.xavier_uniform_``.
Biases start at 0. See :func:`xavier_bounds_by_node`.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch
from torch import nn


class SupportsToArray(Protocol):
    """A sparse matrix that can be densified (``scipy.sparse`` matrices)."""

    def toarray(self) -> npt.NDArray[Any]:
        """Return the matrix as a dense array."""
        ...


MaskLike = torch.Tensor | npt.NDArray[Any] | SupportsToArray
"""A mask as accepted by :class:`MaskedLinear`."""


def as_bool_mask(mask: MaskLike, shape: tuple[int, int]) -> torch.Tensor:
    """Validate a mask and return it as a boolean CPU tensor of its own.

    Args:
        mask: Boolean matrix, or a numeric one that holds only 0 and 1. A
            torch tensor, a numpy array or a ``scipy.sparse`` matrix (as read
            with ``scipy.sparse.load_npz`` from ``data/processed/masks/``).
        shape: Expected ``(in_features, out_features)``.

    Returns:
        A boolean tensor of that shape that shares no memory with ``mask``.

    Raises:
        TypeError: If ``mask`` is none of the accepted types.
        ValueError: If it is not 2-D, has another shape, or holds a value
            other than 0 and 1.
    """
    # Every branch copies: the buffer must not follow later changes of `mask`.
    if isinstance(mask, torch.Tensor):
        dense = mask.detach().to("cpu").clone()
    elif isinstance(mask, np.ndarray):
        dense = torch.tensor(mask)
    else:
        to_array = getattr(mask, "toarray", None)
        if to_array is None:
            raise TypeError(
                "mask must be a torch tensor, a numpy array or a scipy sparse "
                f"matrix; got {type(mask).__name__}"
            )
        dense = torch.tensor(np.asarray(to_array()))
    if dense.ndim != 2:
        raise ValueError(f"mask must be 2-D; got {dense.ndim} dimension(s)")
    got = (int(dense.shape[0]), int(dense.shape[1]))
    if got != shape:
        hint = " (it looks transposed)" if got == shape[::-1] else ""
        raise ValueError(
            "mask must have shape (in_features, out_features) = "
            f"{shape}; got {got}{hint}"
        )
    if dense.dtype != torch.bool:
        if not bool(((dense == 0) | (dense == 1)).all()):
            raise ValueError("mask must be boolean or hold only 0 and 1")
        dense = dense != 0
    return dense


def xavier_bounds_by_node(mask: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Bound ``a_j`` of the uniform initialization of each node.

    ``a_j = gain * sqrt(6 / (n_in + n_out)) * sqrt(n_in / s_j)``, where
    ``s_j`` is the number of inputs connected to node ``j`` (module
    docstring). The variance of a weight of node ``j`` is ``a_j**2 / 3``.

    Args:
        mask: Boolean tensor ``(in_features, out_features)``.
        gain: Multiplier of every bound (1 for a linear layer).

    Returns:
        Float32 tensor of length ``out_features``; 0 for a node with no
        connection, which has no weight to draw.
    """
    n_in, n_out = int(mask.shape[0]), int(mask.shape[1])
    sizes = mask.sum(dim=0).to(torch.float32)
    dense_bound = gain * math.sqrt(6.0 / (n_in + n_out))
    scale = torch.sqrt(n_in / sizes.clamp(min=1.0))
    return torch.where(sizes > 0, dense_bound * scale, torch.zeros_like(sizes))


def masked_xavier_uniform(
    mask: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw the initial weights of a masked layer (module docstring).

    One uniform number is drawn for every entry of the dense matrix, on the
    CPU, scaled by the bound of its node (:func:`xavier_bounds_by_node`), and
    the entries outside the mask are then set to 0. The uniform number behind
    a connection therefore depends on the seed and on its position only, never
    on the rest of the mask or on the device.

    Args:
        mask: Boolean tensor ``(in_features, out_features)``; nodes are its
            columns.
        generator: CPU generator to draw from; the global one if ``None``.

    Returns:
        Float32 CPU tensor of the shape of ``mask``.
    """
    cpu_mask = mask.to("cpu")
    bounds = xavier_bounds_by_node(cpu_mask)
    uniform = torch.rand(
        int(cpu_mask.shape[0]), int(cpu_mask.shape[1]), generator=generator
    )
    values = (2.0 * uniform - 1.0) * bounds
    return values.masked_fill(~cpu_mask, 0.0)


class MaskedLinear(nn.Module):
    """Linear layer ``y = x @ (W * M) + b`` with a fixed boolean mask ``M``.

    Args:
        in_features: Size of each input sample.
        out_features: Number of nodes (size of each output sample).
        mask: Boolean matrix ``(in_features, out_features)``;
            ``mask[i, j]`` says whether input ``i`` feeds node ``j``. See
            :func:`as_bool_mask` for the accepted types. It is copied.
        bias: If ``False`` the layer has no additive bias.
        generator: CPU generator of the initial draw (keyword only); the
            global torch generator if ``None``. It lets a model build its
            layers without touching the global generator.

    Attributes:
        weight: Parameter ``(in_features, out_features)``, the transpose of
            the ``torch.nn.Linear`` layout. Its entries outside the mask are 0
            and are never used by the forward pass; read :meth:`masked_weight`
            for the weights the layer applies.
        bias: Parameter ``(out_features,)`` or ``None``.
        mask: Boolean buffer. It is saved in the ``state_dict`` and replaced
            by ``load_state_dict``, so the mask travels with its weights.

    Note:
        ``weight`` is dense, so ``sum(p.numel() for p in layer.parameters())``
        counts the masked entries too; :attr:`n_effective_parameters` counts
        only the connections and the biases.

        A node without connections is allowed and outputs its bias; an input
        without connections is ignored.

        Unless ``generator`` is given, the initialization draws from the
        global torch generator, so call ``torch.manual_seed`` (or
        ``set_all_seeds``) before building the layer.
    """

    in_features: int
    out_features: int
    mask: torch.Tensor
    weight: nn.Parameter
    bias: nn.Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mask: MaskLike,
        bias: bool = True,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                "in_features and out_features must be positive; got "
                f"{in_features} and {out_features}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("mask", as_bool_mask(mask, (in_features, out_features)))
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters(generator)

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw the weights again: 0 outside the mask, scaled Xavier inside.

        The draw is :func:`masked_xavier_uniform`; biases are set to 0.

        Args:
            generator: CPU generator to draw from; the global one if ``None``.
        """
        values = masked_xavier_uniform(self.mask, generator)
        with torch.no_grad():
            self.weight.copy_(values)
            if self.bias is not None:
                self.bias.zero_()

    def masked_weight(self) -> torch.Tensor:
        """Return ``W * M``, the weights the layer applies (differentiable).

        Penalties and the stability analysis read this, not ``weight``.
        """
        return self.weight * self.mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: Tensor ``(..., in_features)``.

        Returns:
            Tensor ``(..., out_features)``.
        """
        out = x @ self.masked_weight()
        if self.bias is not None:
            out = out + self.bias
        return out

    @property
    def node_sizes(self) -> torch.Tensor:
        """Number of inputs connected to each node (int64, ``out_features``)."""
        return self.mask.sum(dim=0)

    @property
    def n_connections(self) -> int:
        """Number of connections, i.e. of weights inside the mask."""
        return int(self.mask.sum().item())

    @property
    def n_effective_parameters(self) -> int:
        """Connections plus biases: the parameters that can change."""
        n_bias = self.out_features if self.bias is not None else 0
        return self.n_connections + n_bias

    def max_abs_outside_mask(self) -> float:
        """Largest absolute weight outside the mask; 0.0 unless tampered with.

        Returns 0.0 for a full mask.
        """
        outside = self.weight.detach()[~self.mask]
        if outside.numel() == 0:
            return 0.0
        return float(outside.abs().max().item())

    def extra_repr(self) -> str:
        """Summary shown by ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"connections={self.n_connections}, bias={self.bias is not None}"
        )
